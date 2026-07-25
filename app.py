from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from action_engine import (
    action_pathway,
    build_action_package,
    load_decision_ledger,
    record_decision,
)
from bayesian_model import CAUSE_DISPLAY, SUBCAUSES
from data_validation import run_data_audit, run_model_audit
from order_narrative import (
    CONVERSION_LOSS_RATE,
    PENALTY_RATE,
    add_order_impacts,
    build_order_narrative,
)
from output_tables import persist_output_tables
from rca_engine import RCA_CAUSES, derive_closed_order_rca
from risk_model import (
    estimate_post_action_risk,
    explain_active_order,
    score_active_orders,
    train_risk_models,
)
from rollups import build_entity_rollups
from scoring_history import record_scoring_run
from manager_dashboard import render_dashboard


render_dashboard()
st.stop()


DATA_DIR = Path(__file__).parent
ACTIVE_STATUSES = ["Open", "Allocated", "Ready to Ship", "Shipped"]
DATETIME_COLUMNS = [
    "order_datetime",
    "promised_window_start",
    "promised_window_end",
    "planned_ship_datetime",
    "ready_to_ship_datetime",
    "actual_ship_datetime",
    "actual_delivery_datetime",
]


@st.cache_data
def load_data() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    orders = pd.read_excel(DATA_DIR / "orders_shipment.xlsx")
    inventory = pd.read_excel(DATA_DIR / "inventory_current.xlsx")
    skus = pd.read_excel(DATA_DIR / "sku_master.xlsx")
    dcs = pd.read_excel(DATA_DIR / "dc_master.xlsx")
    purchase_orders = pd.read_excel(DATA_DIR / "vendor_po_data.xlsx")

    for column in DATETIME_COLUMNS:
        orders[column] = pd.to_datetime(orders[column])
    inventory["inventory_as_of_datetime"] = pd.to_datetime(
        inventory["inventory_as_of_datetime"]
    )
    for column in [
        "po_raised_date",
        "promised_delivery_date",
        "actual_delivery_date",
    ]:
        purchase_orders[column] = pd.to_datetime(purchase_orders[column])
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
            ),
        )
    )
    inventory["below_safety_stock"] = (
        inventory["free_stock"] <= inventory["safety_stock_quantity"]
    )
    return orders, inventory, skus, dcs, rca


@st.cache_resource
def load_risk_models() -> dict:
    return train_risk_models(DATA_DIR)


@st.cache_data
def load_data_audit() -> pd.DataFrame:
    results = run_data_audit(DATA_DIR)
    results.to_csv(DATA_DIR / "data_quality_audit.csv", index=False)
    return results


@st.cache_data
def load_persisted_data_audit() -> pd.DataFrame:
    path = DATA_DIR / "data_quality_audit.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def format_integer(value: int | float) -> str:
    return f"{value:,.0f}"


def format_currency(value: int | float) -> str:
    return f"${value:,.0f}"


def format_compact_currency(value: int | float) -> str:
    absolute = abs(value)
    if absolute >= 1_000_000_000:
        return f"${value / 1_000_000_000:.1f}B"
    if absolute >= 1_000_000:
        return f"${value / 1_000_000:.1f}M"
    if absolute >= 1_000:
        return f"${value / 1_000:.1f}K"
    return f"${value:,.0f}"


st.set_page_config(
    page_title="OTIF Performance Intelligence",
    page_icon="📦",
    layout="wide",
)
st.markdown(
    """
    <style>
    :root {
        --k-purple: #5A2A82;
        --k-purple-dark: #321543;
        --k-purple-mid: #8055A5;
        --k-lavender: #F2EDF6;
        --k-grey-050: #FAFAFA;
        --k-grey-100: #F3F3F3;
        --k-grey-300: #D5D5D5;
        --k-grey-600: #666666;
        --k-black: #111111;
        --k-white: #FFFFFF;
    }

    .stApp {
        background: var(--k-white);
        color: var(--k-black);
    }

    .stApp p,
    .stApp li,
    .stApp label,
    .stApp small,
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stWidgetLabel"],
    .stApp [data-testid="stExpander"] summary,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span {
        color: var(--k-black) !important;
    }

    [data-testid="stHeader"] {
        background: rgba(255, 255, 255, 0.96);
        border-bottom: 1px solid var(--k-grey-300);
    }

    [data-testid="stSidebar"] {
        background: var(--k-grey-100);
        border-right: 1px solid var(--k-grey-300);
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: var(--k-purple-dark);
    }

    h1 {
        color: var(--k-purple);
        font-weight: 700;
    }

    h2, h3 {
        color: var(--k-black);
        font-weight: 650;
    }

    a {
        color: var(--k-purple);
    }

    [data-testid="stMetric"] {
        background: var(--k-white);
        border: 1px solid var(--k-grey-300);
        border-top: 3px solid var(--k-purple);
        border-radius: 4px;
        padding: 0.75rem 0.9rem;
        box-shadow: 0 1px 2px rgba(17, 17, 17, 0.05);
    }

    [data-testid="stMetricLabel"] {
        color: var(--k-grey-600);
    }

    [data-testid="stMetricValue"] {
        color: var(--k-purple-dark);
    }

    [data-testid="stTabs"] button {
        color: var(--k-grey-600);
        font-weight: 600;
    }

    [data-testid="stTabs"] button[aria-selected="true"] {
        color: var(--k-purple);
        border-bottom-color: var(--k-purple);
    }

    .stButton > button,
    .stDownloadButton > button,
    [data-testid="stFormSubmitButton"] > button {
        background: var(--k-purple);
        color: var(--k-white);
        border: 1px solid var(--k-purple);
        border-radius: 3px;
        font-weight: 650;
    }

    .stButton > button *,
    .stDownloadButton > button *,
    [data-testid="stFormSubmitButton"] > button * {
        color: var(--k-white) !important;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover {
        background: var(--k-purple-dark);
        color: var(--k-white);
        border-color: var(--k-purple-dark);
    }

    [data-testid="stExpander"] {
        background: var(--k-grey-050);
        border: 1px solid var(--k-grey-300);
        border-radius: 4px;
    }

    [data-testid="stAlert"] {
        background: var(--k-lavender);
        color: var(--k-black);
        border: 1px solid var(--k-purple-mid);
        border-radius: 4px;
    }

    [data-testid="stAlert"] *,
    [data-testid="stMetricLabel"] *,
    [data-testid="stMetricValue"] * {
        color: inherit !important;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--k-grey-300);
        border-radius: 4px;
    }

    div[data-baseweb="select"] > div,
    .stTextInput input,
    .stTextArea textarea,
    .stNumberInput input,
    .stDateInput input,
    .stTimeInput input {
        background: var(--k-white);
        border-color: var(--k-grey-300);
        color: var(--k-black);
    }

    div[data-baseweb="select"] input,
    div[data-baseweb="select"] span,
    [role="listbox"],
    [role="option"] {
        color: var(--k-black) !important;
        background-color: var(--k-white);
    }

    span[data-baseweb="tag"] {
        background: var(--k-purple) !important;
    }

    span[data-baseweb="tag"],
    span[data-baseweb="tag"] * {
        color: var(--k-white) !important;
    }

    input::placeholder,
    textarea::placeholder {
        color: var(--k-grey-600) !important;
        opacity: 1;
    }

    div[data-baseweb="select"] > div:focus-within,
    .stTextInput input:focus,
    .stTextArea textarea:focus,
    .stNumberInput input:focus {
        border-color: var(--k-purple);
        box-shadow: 0 0 0 1px var(--k-purple);
    }

    .stProgress > div > div > div > div {
        background: var(--k-purple);
    }

    hr {
        border-color: var(--k-grey-300);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

orders, inventory, _, dcs, rca = load_data()
risk_models = load_risk_models()
as_of = inventory["inventory_as_of_datetime"].max()

st.title("OTIF Performance Intelligence")
st.warning(
    "Synthetic pilot dataset — model outputs and financial impacts are illustrative."
)
st.caption(
    f"Operational overview using the supplied order and inventory data · "
    f"Data as of {as_of:%d %b %Y, %H:%M}"
)
with st.expander("Three-minute demo walkthrough"):
    st.markdown(
        "1. **Portfolio:** show calibrated OTIF exposure and entity hotspots.\n"
        "2. **Active order:** open a curated scenario to explain risk, pathways, "
        "sub-causes, Shapley attribution, impact, and action.\n"
        "3. **Historical proof:** open the multi-cause RCA scenario to show the "
        "deterministic rule engine.\n"
        "4. **Trust:** finish with chronological validation, output history, and "
        "the on-demand eight-table audit."
    )


def reset_sidebar_filters() -> None:
    for key in [
        "global_search",
        "decision_queue",
        "analysis_period",
        "custom_period",
        "risk_tiers",
        "hours_to_promise_filter",
        "dc_filter",
        "pathway_filter",
        "category_filter",
        "customer_filter",
        "vendor_filter",
        "lane_filter",
        "subcause_filter",
        "evidence_filter",
        "confidence_filter",
        "disagreement_filter",
        "risk_threshold_filter",
        "owner_filter",
        "action_status_filter",
        "presentation_mode",
    ]:
        st.session_state.pop(key, None)


with st.sidebar:
    st.header("FIND & PRIORITIZE")
    global_search = st.text_input(
        "Search order or entity",
        placeholder="Order, SKU, Vendor, DC, Customer or Lane",
        key="global_search",
    )
    decision_queue = st.selectbox(
        "Decision queue",
        ["All active orders", "Prevent", "Recover", "Monitor", "Contested"],
        key="decision_queue",
    )
    analysis_period = st.selectbox(
        "Analysis period",
        [
            "All dates",
            "Today",
            "Next 24 hours",
            "Next 3 days",
            "Next 7 days",
            "Current month",
            "Custom date range",
        ],
        key="analysis_period",
    )
    custom_period = None
    if analysis_period == "Custom date range":
        custom_period = st.date_input(
            "Promise / delivery dates",
            value=(as_of.date(), (as_of + pd.Timedelta(days=7)).date()),
            key="custom_period",
        )
    risk_tiers = st.multiselect(
        "Risk tier",
        ["Critical", "High", "Medium", "Low"],
        key="risk_tiers",
    )
    hours_to_promise_filter = st.selectbox(
        "Hours to promise",
        ["All", "Already overdue", "<6 hours", "6–24 hours", "1–3 days", ">3 days"],
        key="hours_to_promise_filter",
    )
    st.header("PORTFOLIO SCOPE")
    dc_labels = {
        f"{row.dc_id} — {row.dc_name}": row.dc_id
        for row in dcs.itertuples()
    }
    selected_dc_labels = st.multiselect(
        "Distribution center",
        list(dc_labels),
        key="dc_filter",
    )
    selected_dcs = [dc_labels[label] for label in selected_dc_labels]
    selected_pathways = st.multiselect(
        "Dominant pathway",
        [
            "Vendor / Procurement",
            "Inventory Availability",
            "DC / Warehouse",
            "Transportation / Carrier",
            "Customer Delivery",
        ],
        key="pathway_filter",
    )
    with st.expander("More portfolio filters"):
        category_options = sorted(
            orders["category"].dropna().unique().tolist()
        )
        selected_categories = st.multiselect(
            "SKU category",
            category_options,
            key="category_filter",
        )
        selected_customers = st.multiselect(
            "Customer",
            sorted(orders["customer_id"].dropna().unique().tolist()),
            key="customer_filter",
        )
        vendor_master = risk_models["sources"]["vendors"]
        vendor_labels = {
            f"{row.vendor_id} — {row.vendor_name} ({row.vendor_region})": row.vendor_id
            for row in vendor_master.itertuples()
        }
        selected_vendor_labels = st.multiselect(
            "Vendor",
            list(vendor_labels),
            key="vendor_filter",
        )
        selected_vendors = [
            vendor_labels[label] for label in selected_vendor_labels
        ]
        lane_options = sorted(
            (
                orders["dc_id"].astype(str)
                + " → "
                + orders["carrier_id"].fillna("Unassigned").astype(str)
                + " → "
                + orders["destination_pincode"].astype(str)
            ).unique()
        )
        selected_lanes = st.multiselect(
            "Carrier / lane",
            lane_options,
            key="lane_filter",
        )
    with st.expander("Diagnosis & confidence"):
        selected_subcauses = st.multiselect(
            "Sub-root cause",
            [display for display, _ in SUBCAUSES.values()],
            key="subcause_filter",
        )
        selected_evidence_status = st.multiselect(
            "Evidence status",
            ["Confirmed", "Probable", "Unresolved", "Not yet observable"],
            key="evidence_filter",
        )
        selected_confidence = st.multiselect(
            "Confidence",
            ["High", "Medium", "Low"],
            key="confidence_filter",
        )
        disagreement_only = st.checkbox(
            "Model disagreement only",
            key="disagreement_filter",
        )
    with st.expander("Impact, action & ownership"):
        risk_threshold_filter = st.selectbox(
            "Risk threshold / capacity",
            [
                "All scored orders",
                "Above model threshold",
                "Above 50%",
                "Above 70%",
                "Above 90%",
                "Top 25",
                "Top 50",
                "Top 100",
            ],
            index=0,
            key="risk_threshold_filter",
        )
        selected_owners = st.multiselect(
            "Recommended owner",
            [
                "Planner",
                "Inventory / Procurement",
                "Transportation",
                "DC / Warehouse Operations",
                "Order Operations",
            ],
            key="owner_filter",
        )
        selected_action_statuses = st.multiselect(
            "Action status",
            [
                "New",
                "Approved",
                "Modified",
                "Rejected",
                "Deferred",
                "Executed",
            ],
            key="action_status_filter",
        )
    st.button(
        "Reset all filters",
        on_click=reset_sidebar_filters,
        width="stretch",
    )
    category_options = sorted(orders["category"].dropna().unique().tolist())
    selected_categories = st.multiselect("SKU category", category_options)

filtered_orders = orders.copy()
filtered_inventory = inventory.copy()
if selected_dcs:
    filtered_orders = filtered_orders[filtered_orders["dc_id"].isin(selected_dcs)]
    filtered_inventory = filtered_inventory[
        filtered_inventory["dc_id"].isin(selected_dcs)
    ]
if selected_categories:
    filtered_orders = filtered_orders[
        filtered_orders["category"].isin(selected_categories)
    ]
    filtered_inventory = filtered_inventory[
        filtered_inventory["category"].isin(selected_categories)
    ]

delivered = filtered_orders[filtered_orders["order_status"] == "Delivered"].copy()
delivered["time_failure"] = (
    delivered["actual_delivery_datetime"] > delivered["promised_window_end"]
)
delivered["full_failure"] = (
    delivered["delivered_quantity"] < delivered["ordered_quantity"]
)
delivered["otif_success"] = ~(
    delivered["time_failure"] | delivered["full_failure"]
)
period_start = None
period_end = None
if analysis_period == "Today":
    period_start = as_of.normalize()
    period_end = period_start + pd.Timedelta(days=1)
elif analysis_period == "Next 24 hours":
    period_start = as_of
    period_end = as_of + pd.Timedelta(hours=24)
elif analysis_period == "Next 3 days":
    period_start = as_of
    period_end = as_of + pd.Timedelta(days=3)
elif analysis_period == "Next 7 days":
    period_start = as_of
    period_end = as_of + pd.Timedelta(days=7)
elif analysis_period == "Current month":
    period_start = as_of.to_period("M").start_time
    period_end = as_of.to_period("M").end_time + pd.Timedelta(microseconds=1)
elif analysis_period == "Custom date range" and custom_period:
    custom_dates = list(custom_period)
    if len(custom_dates) == 2:
        period_start = pd.Timestamp(custom_dates[0])
        period_end = pd.Timestamp(custom_dates[1]) + pd.Timedelta(days=1)
if period_start is not None and analysis_period in {
    "Today",
    "Current month",
    "Custom date range",
}:
    delivered = delivered[
        delivered["actual_delivery_datetime"].ge(period_start)
        & delivered["actual_delivery_datetime"].lt(period_end)
    ]
delivered_rca = delivered.merge(
    rca[
        [
            "order_line_id",
            *RCA_CAUSES,
            "rca_unresolved",
            "primary_category",
            "primary_cause",
            "secondary_causes",
            "matched_po_id",
        ]
    ],
    on="order_line_id",
    how="left",
)
delivered_rca["cause_count"] = delivered_rca[list(RCA_CAUSES)].sum(axis=1)

active = filtered_orders[
    filtered_orders["order_status"].isin(ACTIVE_STATUSES)
].copy()
active["hours_to_promise"] = (
    active["promised_window_end"] - as_of
).dt.total_seconds() / 3600
active["quantity_gap"] = (
    active["ordered_quantity"] - active["allocated_quantity"]
).clip(lower=0)
active = score_active_orders(active, risk_models, as_of).merge(
    filtered_inventory[
        [
            "sku_id",
            "dc_id",
            "free_stock",
            "safety_stock_quantity",
            "below_safety_stock",
        ]
    ],
    on=["sku_id", "dc_id"],
    how="left",
)
conflict_candidates = active[
    active["risk_tier"].eq("High")
    & (active["quantity_gap"] > 0)
    & active["free_stock"].notna()
]
contested_resources = (
    conflict_candidates.groupby(["sku_id", "dc_id"], as_index=False)
    .agg(
        competing_orders=("order_id", "nunique"),
        unallocated_demand=("quantity_gap", "sum"),
        free_stock=("free_stock", "first"),
    )
)
contested_resources = contested_resources[
    (contested_resources["competing_orders"] >= 2)
    & (contested_resources["unallocated_demand"] > contested_resources["free_stock"])
].copy()
contested_resources["uncovered_units"] = (
    contested_resources["unallocated_demand"] - contested_resources["free_stock"]
)
active = active.merge(
    contested_resources[
        [
            "sku_id",
            "dc_id",
            "competing_orders",
            "unallocated_demand",
            "uncovered_units",
        ]
    ],
    on=["sku_id", "dc_id"],
    how="left",
)
active["resource_contested"] = active["competing_orders"].notna()
active = add_order_impacts(active)
active["risk_tier"] = pd.cut(
    active["overall_risk"],
    bins=[-0.001, 0.40, 0.70, 0.90, 1.001],
    labels=["Low", "Medium", "High", "Critical"],
)
shipment_deadline_breached = (
    active["planned_ship_datetime"].lt(as_of)
    & (
        active["actual_ship_datetime"].isna()
        | active["actual_ship_datetime"].gt(as_of)
    )
)
active["recoverability_status"] = "Monitor"
active.loc[
    active["hours_to_promise"].lt(0) | shipment_deadline_breached,
    "recoverability_status",
] = "Recover"
active.loc[
    active["recoverability_status"].eq("Monitor")
    & active["overall_risk"].ge(0.50),
    "recoverability_status",
] = "Prevent"
active["current_failure_status"] = active["hours_to_promise"].lt(0).map(
    {True: "Time failure confirmed", False: "Not breached"}
)
active["time_risk_display"] = active["model_time_probability"].map(
    lambda value: f"{value:.0%}"
)
active.loc[
    active["current_time_failure_confirmed"],
    "time_risk_display",
] = "Confirmed"
active["overall_risk_display"] = active["model_overall_probability"].map(
    lambda value: f"{value:.0%}"
)
active.loc[
    active["current_time_failure_confirmed"],
    "overall_risk_display",
] = "Failure confirmed"
active["recommended_owner"] = "Planner"
active.loc[
    ~active["resource_contested"] & active["full_alert"],
    "recommended_owner",
] = "Inventory / Procurement"
active.loc[
    ~active["resource_contested"]
    & ~active["full_alert"]
    & active["time_alert"]
    & active["actual_ship_datetime"].notna(),
    "recommended_owner",
] = "Transportation"
active.loc[
    ~active["resource_contested"]
    & ~active["full_alert"]
    & active["time_alert"]
    & active["actual_ship_datetime"].isna(),
    "recommended_owner",
] = "DC / Warehouse Operations"
active.loc[
    ~active["resource_contested"]
    & ~active["full_alert"]
    & ~active["time_alert"],
    "recommended_owner",
] = "Order Operations"
active["action_status"] = "New"
decision_ledger = load_decision_ledger(DATA_DIR / "outputs")
if not decision_ledger.empty:
    latest_decisions = (
        decision_ledger.assign(
            decision_timestamp=pd.to_datetime(
                decision_ledger["decision_timestamp"]
            )
        )
        .sort_values("decision_timestamp")
        .drop_duplicates("order_line_id", keep="last")
        .set_index("order_line_id")["planner_decision"]
    )
    active["action_status"] = (
        active["order_line_id"]
        .map(latest_decisions)
        .fillna("New")
    )
active["top_probable_sub_root_cause"] = active[
    "top_probable_subcauses"
].str.split(" · ").str[0]
vendor_context = (
    risk_models["sources"]["purchase_orders"]
    .merge(
        risk_models["sources"]["vendors"],
        on="vendor_id",
        how="left",
    )
    .groupby(["sku_id", "dc_id"], as_index=False)
    .agg(
        linked_vendor_ids=("vendor_id", lambda values: " | ".join(sorted(set(values)))),
        linked_vendor_names=(
            "vendor_name",
            lambda values: " | ".join(sorted(set(values.dropna()))),
        ),
    )
)
active = active.merge(vendor_context, on=["sku_id", "dc_id"], how="left")
active["linked_vendor_ids"] = active["linked_vendor_ids"].fillna("")
active["linked_vendor_names"] = active["linked_vendor_names"].fillna("")
active["lane"] = (
    active["dc_id"].astype(str)
    + " → "
    + active["carrier_id"].fillna("Unassigned").astype(str)
    + " → "
    + active["destination_pincode"].astype(str)
)
active_portfolio = active.copy()
entity_rollups = build_entity_rollups(
    active_portfolio,
    risk_models["sources"]["purchase_orders"],
    risk_models["sources"]["vendors"],
    as_of,
)
open_order_predictions, entity_risk_scores = persist_output_tables(
    active_portfolio,
    entity_rollups,
    DATA_DIR / "outputs",
    as_of,
)
scoring_runs, prediction_history = record_scoring_run(
    open_order_predictions,
    entity_risk_scores,
    risk_models,
    DATA_DIR / "outputs",
    CONVERSION_LOSS_RATE,
    PENALTY_RATE,
)

if period_start is not None:
    active = active[
        active["promised_window_end"].ge(period_start)
        & active["promised_window_end"].lt(period_end)
    ]
if selected_customers:
    active = active[active["customer_id"].isin(selected_customers)]
if selected_vendors:
    active = active[
        active["linked_vendor_ids"].apply(
            lambda value: any(
                vendor in value.split(" | ") for vendor in selected_vendors
            )
        )
    ]
if selected_lanes:
    active = active[active["lane"].isin(selected_lanes)]
if selected_pathways:
    active = active[
        active["dominant_attributed_pathway"].isin(selected_pathways)
    ]
if risk_tiers:
    active = active[active["risk_tier"].astype(str).isin(risk_tiers)]
if decision_queue == "Prevent":
    active = active[active["recoverability_status"].eq("Prevent")]
elif decision_queue == "Recover":
    active = active[active["recoverability_status"].eq("Recover")]
elif decision_queue == "Monitor":
    active = active[active["recoverability_status"].eq("Monitor")]
elif decision_queue == "Contested":
    active = active[active["resource_contested"]]
if hours_to_promise_filter == "Already overdue":
    active = active[active["hours_to_promise"].lt(0)]
elif hours_to_promise_filter == "<6 hours":
    active = active[
        active["hours_to_promise"].ge(0)
        & active["hours_to_promise"].lt(6)
    ]
elif hours_to_promise_filter == "6–24 hours":
    active = active[
        active["hours_to_promise"].ge(6)
        & active["hours_to_promise"].lt(24)
    ]
elif hours_to_promise_filter == "1–3 days":
    active = active[
        active["hours_to_promise"].ge(24)
        & active["hours_to_promise"].lt(72)
    ]
elif hours_to_promise_filter == ">3 days":
    active = active[active["hours_to_promise"].ge(72)]
if selected_confidence:
    active = active[
        active["pathway_confidence"].isin(selected_confidence)
    ]
if disagreement_only:
    active = active[active["model_disagreement"]]
if selected_owners:
    active = active[active["recommended_owner"].isin(selected_owners)]
if selected_action_statuses:
    active = active[active["action_status"].isin(selected_action_statuses)]
if selected_subcauses:
    selected_subcause_keys = [
        key
        for key, (display, _) in SUBCAUSES.items()
        if display in selected_subcauses
    ]
    active = active[
        pd.concat(
            [
                active[f"{key}_status"].ne("Unresolved")
                for key in selected_subcause_keys
            ],
            axis=1,
        ).any(axis=1)
    ]
if selected_evidence_status:
    status_masks = []
    subcause_status_columns = [
        f"{key}_status" for key in SUBCAUSES
    ]
    for status in selected_evidence_status:
        if status == "Not yet observable":
            status_masks.append(
                active[subcause_status_columns].eq("Unresolved").all(axis=1)
                & active["evidence_coverage"].lt(1)
            )
        else:
            status_masks.append(
                active[subcause_status_columns].eq(status).any(axis=1)
            )
    active = active[pd.concat(status_masks, axis=1).any(axis=1)]
if global_search:
    searchable = active[
        [
            "order_id",
            "order_line_id",
            "sku_id",
            "sku_name",
            "dc_id",
            "dc_name",
            "customer_id",
            "carrier_id",
            "destination_pincode",
            "lane",
            "linked_vendor_ids",
            "linked_vendor_names",
        ]
    ].fillna("").astype(str).agg(" ".join, axis=1)
    active = active[searchable.str.contains(global_search, case=False, regex=False)]
if risk_threshold_filter == "Above model threshold":
    active = active[active["overall_alert"]]
elif risk_threshold_filter == "Above 50%":
    active = active[active["overall_risk"].ge(0.50)]
elif risk_threshold_filter == "Above 70%":
    active = active[active["overall_risk"].ge(0.70)]
elif risk_threshold_filter == "Above 90%":
    active = active[active["overall_risk"].ge(0.90)]
elif risk_threshold_filter.startswith("Top "):
    top_n = int(risk_threshold_filter.split()[-1])
    active = (
        active.assign(
            queue_rank=active["recoverability_status"].map(
                {"Prevent": 0, "Recover": 1, "Monitor": 2}
            )
        )
        .sort_values(
            ["queue_rank", "overall_risk", "value_at_risk"],
            ascending=[True, False, False],
        )
        .drop(columns="queue_rank")
        .head(top_n)
    )
if active.empty:
    st.warning(
        "No active orders match the current filters. Reset or broaden the "
        "sidebar selection."
    )
    st.stop()
entity_rollups = build_entity_rollups(
    active,
    risk_models["sources"]["purchase_orders"],
    risk_models["sources"]["vendors"],
    as_of,
)

scenario_catalog = {
    "Executive overview": {
        "tab": "Entity Hotspots & Inventory",
        "order_id": None,
        "description": "Start with portfolio exposure and ranked business hotspots.",
    }
}
contested_candidates = active[active["resource_contested"]].sort_values(
    ["uncovered_units", "value_at_risk"],
    ascending=False,
)
if not contested_candidates.empty:
    contested_id = contested_candidates.iloc[0]["order_id"]
    scenario_catalog["Contested inventory decision"] = {
        "tab": "Prevent–Recover–Monitor Queue",
        "order_id": contested_id,
        "description": (
            f"Inspect {contested_id}: multiple high-risk orders compete for "
            "insufficient free stock."
        ),
    }
advance_candidates = active[
    (active["hours_to_promise"] > 24) & active["overall_alert"]
].copy()
advance_candidates["largest_actionable_contribution"] = advance_candidates[
    [
        "overall_vendor_risk_contribution",
        "overall_inventory_risk_contribution",
        "overall_dc_risk_contribution",
        "overall_transport_risk_contribution",
        "overall_customer_risk_contribution",
    ]
].clip(lower=0).max(axis=1)
advance_candidates = advance_candidates.sort_values(
    ["largest_actionable_contribution", "value_at_risk"],
    ascending=False,
)
if not advance_candidates.empty:
    advance_id = advance_candidates.iloc[0]["order_id"]
    scenario_catalog["Pre-breach high-risk order"] = {
        "tab": "Prevent–Recover–Monitor Queue",
        "order_id": advance_id,
        "description": (
            f"Inspect {advance_id}: demonstrate intervention lead time before "
            "the customer promise expires."
        ),
    }
disagreement_candidates = active[
    active["model_disagreement"] & (active["hours_to_promise"] > 0)
].sort_values(["overall_risk", "value_at_risk"], ascending=False)
if not disagreement_candidates.empty:
    disagreement_id = disagreement_candidates.iloc[0]["order_id"]
    scenario_catalog["XGBoost–Bayesian disagreement"] = {
        "tab": "Prevent–Recover–Monitor Queue",
        "order_id": disagreement_id,
        "description": (
            f"Inspect {disagreement_id}: show why disagreement lowers pathway "
            "confidence instead of being averaged away."
        ),
    }
historical_candidates = delivered_rca[
    ~delivered_rca["otif_success"]
].sort_values(["cause_count", "order_value"], ascending=False)
if not historical_candidates.empty:
    historical_id = historical_candidates.iloc[0]["order_id"]
    scenario_catalog["Multi-cause delivered failure"] = {
        "tab": "Historical RCA Explorer",
        "order_id": historical_id,
        "description": (
            f"Inspect {historical_id}: show primary and contributing causes "
            "derived independently by deterministic rules."
        ),
    }
if not entity_rollups["vendor"].empty:
    top_vendor = entity_rollups["vendor"].iloc[0]
    scenario_catalog["Vendor hotspot"] = {
        "tab": "Entity Hotspots & Inventory",
        "order_id": None,
        "description": (
            f"Review {top_vendor['vendor_id']} — {top_vendor['vendor_name']}, "
            "ranked by dependency-weighted vendor attribution."
        ),
    }
if not entity_rollups["dc"].empty:
    top_dc = entity_rollups["dc"].iloc[0]
    scenario_catalog["DC-capacity hotspot"] = {
        "tab": "Entity Hotspots & Inventory",
        "order_id": None,
        "description": (
            f"Review {top_dc['dc_id']} — {top_dc['dc_name']} for attributed "
            "risk, overload, and backlog exposure."
        ),
    }
scenario_catalog["Model trust and audit"] = {
    "tab": "Model Trust & Continuous Learning",
    "order_id": None,
    "description": (
        "Review chronological validation, Bayesian calibration, scoring history, "
        "assumptions, and the eight-table audit."
    ),
}
scenario_catalog["Decisions and impact"] = {
    "tab": "Actions, Decisions & Impact",
    "order_id": (
        advance_id if "advance_id" in locals() else None
    ),
    "description": (
        "Review the structured recommendation, model-based what-if estimate, "
        "human decision controls, and pilot scorecard."
    ),
}
with st.sidebar:
    st.divider()
    st.header("Demo scenario")
    selected_scenario_name = st.selectbox(
        "Walkthrough shortcut",
        list(scenario_catalog),
        index=(
            list(scenario_catalog).index("Pre-breach high-risk order")
            if "Pre-breach high-risk order" in scenario_catalog
            else 0
        ),
    )
    presentation_mode = st.checkbox(
        "Presentation mode",
        key="presentation_mode",
    )
selected_scenario = scenario_catalog[selected_scenario_name]
if presentation_mode:
    st.markdown(
        """
        <style>
        [data-testid="stToolbar"], footer {display: none;}
        .block-container {max-width: 1500px; padding-top: 1.5rem;}
        [data-testid="stMetricValue"] {font-size: 1.65rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )
st.info(
    f"**{selected_scenario_name} — open _{selected_scenario['tab']}_.** "
    f"{selected_scenario['description']}"
)

historical_delivered = filtered_orders[
    filtered_orders["order_status"].eq("Delivered")
].copy()
historical_delivered["time_failure"] = (
    historical_delivered["actual_delivery_datetime"]
    > historical_delivered["promised_window_end"]
)
historical_delivered["full_failure"] = (
    historical_delivered["delivered_quantity"]
    < historical_delivered["ordered_quantity"]
)
historical_delivered["otif_success"] = ~(
    historical_delivered["time_failure"]
    | historical_delivered["full_failure"]
)
otif_rate = delivered["otif_success"].mean() if not delivered.empty else 0
successful_count = int(delivered["otif_success"].sum())
late_only_count = int(
    (delivered["time_failure"] & ~delivered["full_failure"]).sum()
)
short_only_count = int(
    (~delivered["time_failure"] & delivered["full_failure"]).sum()
)
both_failure_count = int(
    (delivered["time_failure"] & delivered["full_failure"]).sum()
)
cancelled_count = int(
    filtered_orders["order_status"].eq("Cancelled").sum()
)
missed_orders = delivered[~delivered["otif_success"]]
missed_order_value = missed_orders["order_value"].sum()
latest_historical_delivery = historical_delivered[
    "actual_delivery_datetime"
].max()
current_30d = historical_delivered[
    historical_delivered["actual_delivery_datetime"]
    > latest_historical_delivery - pd.Timedelta(days=30)
]
prior_30d = historical_delivered[
    (
        historical_delivered["actual_delivery_datetime"]
        > latest_historical_delivery - pd.Timedelta(days=60)
    )
    & (
        historical_delivered["actual_delivery_datetime"]
        <= latest_historical_delivery - pd.Timedelta(days=30)
    )
]
current_30d_otif = current_30d["otif_success"].mean()
prior_30d_otif = prior_30d["otif_success"].mean()
otif_trend = current_30d_otif - prior_30d_otif
prevent_count = int(active["recoverability_status"].eq("Prevent").sum())
recover_count = int(active["recoverability_status"].eq("Recover").sum())
monitor_count = int(active["recoverability_status"].eq("Monitor").sum())
expected_risky_lines = active["overall_risk"].sum()
expected_risky_quantity = active["expected_risky_quantity"].sum()
portfolio_value_at_risk = active["value_at_risk"].sum()
estimated_lost_revenue = active["estimated_lost_revenue"].sum()
penalty_exposure = active["penalty_exposure"].sum()
short_allocated_count = int((active["quantity_gap"] > 0).sum())
inventory_pressure_count = int(filtered_inventory["below_safety_stock"].sum())
visible_contested_resources = active.loc[
    active["resource_contested"], ["sku_id", "dc_id"]
].drop_duplicates()

st.header("Executive OTIF Command Centre")
st.subheader("Historical service performance")
historical_metrics = st.columns(7)
historical_metrics[0].metric("Realized OTIF", f"{otif_rate:.1%}")
historical_metrics[1].metric("Delivered", format_integer(len(delivered)))
historical_metrics[2].metric("OTIF successful", format_integer(successful_count))
historical_metrics[3].metric("Late only", format_integer(late_only_count))
historical_metrics[4].metric("Short only", format_integer(short_only_count))
historical_metrics[5].metric("Late + short", format_integer(both_failure_count))
historical_metrics[6].metric("Cancelled", format_integer(cancelled_count))
historical_impact = st.columns(4)
historical_impact[0].metric(
    "30-day OTIF",
    f"{current_30d_otif:.1%}",
    delta=f"{otif_trend:+.1%} vs prior 30d",
)
historical_impact[1].metric(
    "Historical misses", format_integer(len(missed_orders))
)
historical_impact[2].metric(
    "Missed-order value", format_compact_currency(missed_order_value)
)
historical_impact[3].metric(
    "Top originating pathway",
    (
        delivered_rca.loc[
            ~delivered_rca["otif_success"], "primary_category"
        ].mode().iloc[0]
        if (~delivered_rca["otif_success"]).any()
        else "None"
    ),
)

st.subheader("Current portfolio exposure")
current_metrics = st.columns(5)
current_metrics[0].metric("Prevent", format_integer(prevent_count))
current_metrics[1].metric("Recover", format_integer(recover_count))
current_metrics[2].metric("Monitor", format_integer(monitor_count))
current_metrics[3].metric(
    "Expected risky lines", f"{expected_risky_lines:,.1f}"
)
current_metrics[4].metric(
    "Expected risky quantity", f"{expected_risky_quantity:,.0f}"
)
current_impact = st.columns(5)
current_impact[0].metric(
    "Portfolio value at risk", format_compact_currency(portfolio_value_at_risk)
)
current_impact[1].metric(
    "Portfolio lost revenue", format_compact_currency(estimated_lost_revenue)
)
current_impact[2].metric(
    "Portfolio penalty exposure", format_compact_currency(penalty_exposure)
)
current_impact[3].metric(
    "Inventory positions ≤ safety", format_integer(inventory_pressure_count)
)
current_impact[4].metric(
    "Contested resources", format_integer(len(visible_contested_resources))
)

st.divider()
left_chart, right_chart = st.columns(2)

with left_chart:
    st.subheader("Order lifecycle")
    status_counts = (
        filtered_orders["order_status"]
        .value_counts()
        .rename_axis("Status")
        .rename("Orders")
    )
    st.bar_chart(status_counts, horizontal=True)

with right_chart:
    st.subheader("Delivered-order outcomes")
    outcome_counts = pd.Series(
        {
            "OTIF success": int(delivered["otif_success"].sum()),
            "Late only": int(
                (delivered["time_failure"] & ~delivered["full_failure"]).sum()
            ),
            "Short only": int(
                (~delivered["time_failure"] & delivered["full_failure"]).sum()
            ),
            "Late and short": int(
                (delivered["time_failure"] & delivered["full_failure"]).sum()
            ),
        },
        name="Orders",
    )
    st.bar_chart(outcome_counts, horizontal=True)

(
    active_tab,
    order360_tab,
    hotspot_tab,
    decisions_tab,
    rca_tab,
    quality_tab,
) = st.tabs(
    [
        "Prevent–Recover–Monitor Queue",
        "Order 360",
        "Entity Hotspots & Inventory",
        "Actions, Decisions & Impact",
        "Historical RCA Explorer",
        "Model Trust & Continuous Learning",
    ]
)

with active_tab:
    st.subheader("Prioritized active-order queue")
    queue_metrics = st.columns(6)
    queue_metrics[0].metric("Visible orders", format_integer(len(active)))
    queue_metrics[1].metric("Prevent", format_integer(prevent_count))
    queue_metrics[2].metric("Recover", format_integer(recover_count))
    queue_metrics[3].metric("Monitor", format_integer(monitor_count))
    queue_metrics[4].metric(
        "Contested", format_integer(active["resource_contested"].sum())
    )
    queue_metrics[5].metric(
        "Preventable value at risk",
        format_compact_currency(
            active.loc[
                active["recoverability_status"].eq("Prevent"),
                "value_at_risk",
            ].sum()
        ),
    )
    st.caption(
        "Prevent orders rank first because intervention time remains. Recover "
        "orders are already breached; Monitor orders remain below the 50% "
        f"operational action threshold. {short_allocated_count:,} visible lines "
        "have an allocation shortfall."
    )
    with st.expander("Planner capacity and threshold selection"):
        threshold_capacity = risk_models["threshold_capacity"].copy()
        threshold_capacity["Current portfolio alerts"] = [
            int(active["overall_risk"].ge(threshold).sum())
            for threshold in threshold_capacity["Threshold"]
        ]
        st.dataframe(
            threshold_capacity,
            hide_index=True,
            width="stretch",
            column_config={
                "Threshold": st.column_config.NumberColumn(format="percent"),
                "Recall": st.column_config.NumberColumn(format="percent"),
                "Precision": st.column_config.NumberColumn(format="percent"),
                "Alert share": st.column_config.NumberColumn(format="percent"),
                "Alerts / day": st.column_config.NumberColumn(format="%.1f"),
            },
        )
        st.caption(
            f"Visible queue preset: {risk_threshold_filter}. Thresholds must "
            "balance missed-risk recall with the number of alerts planners can act on."
        )
    with st.expander("Chronological model validation"):
        st.markdown("**Calibrated XGBoost outcomes**")
        validation_display = risk_models["validation"].copy()
        st.dataframe(
            validation_display,
            hide_index=True,
            width="stretch",
            column_config={
                column: st.column_config.NumberColumn(format="%.3f")
                for column in [
                    "Threshold",
                    "ROC AUC",
                    "PR AUC",
                    "Precision",
                    "Recall",
                    "Brier",
                    "Log Loss",
                ]
            },
        )
        st.caption(
            "Models train on the earliest 70% of orders, calibrate and tune "
            "thresholds on the next 15%, and report metrics on the latest 15%."
        )
        st.markdown("**Bayesian causes and outcomes**")
        st.dataframe(
            risk_models["bayesian_validation"],
            hide_index=True,
            width="stretch",
            column_config={
                column: st.column_config.NumberColumn(format="%.3f")
                for column in [
                    "ROC AUC",
                    "PR AUC",
                    "Precision",
                    "Recall",
                    "Brier",
                    "Log Loss",
                    "Top-decile capture",
                ]
            },
        )
        st.caption(
            "Cause metrics exclude unresolved RCA failures and use a 0.5 "
            "posterior threshold. Weighted XGBoost–Bayesian disagreement on the "
            f"latest holdout is {risk_models['bayesian_disagreement_rate']:.1%}."
        )
        st.markdown("**Bayesian calibration bins**")
        st.dataframe(
            risk_models["bayesian_calibration"],
            hide_index=True,
            width="stretch",
            column_config={
                "Mean predicted": st.column_config.NumberColumn(format="%.3f"),
                "Observed rate": st.column_config.NumberColumn(format="%.3f"),
                "Weighted support": st.column_config.NumberColumn(format="%.1f"),
            },
        )
    active_display = active.assign(
        queue_rank=active["recoverability_status"].map(
            {"Prevent": 0, "Recover": 1, "Monitor": 2}
        )
    ).sort_values(
        ["queue_rank", "overall_risk", "value_at_risk", "hours_to_promise"],
        ascending=[True, False, False, True],
    )[
        [
            "order_id",
            "order_line_id",
            "recoverability_status",
            "current_failure_status",
            "order_status",
            "risk_tier",
            "resource_contested",
            "time_risk_display",
            "full_risk",
            "overall_risk_display",
            "pathway_confidence",
            "dominant_attributed_pathway",
            "top_probable_sub_root_cause",
            "evidence_coverage",
            "recommended_owner",
            "action_status",
            "customer_id",
            "sku_id",
            "sku_name",
            "dc_id",
            "carrier_id",
            "lane",
            "promised_window_end",
            "hours_to_promise",
            "ordered_quantity",
            "expected_risky_quantity",
            "value_at_risk",
        ]
    ]
    st.dataframe(
        active_display,
        hide_index=True,
        width="stretch",
        column_config={
            "promised_window_end": st.column_config.DatetimeColumn(
                "Promise deadline", format="DD MMM YYYY, HH:mm"
            ),
            "hours_to_promise": st.column_config.NumberColumn(
                "Hours to promise", format="%.1f"
            ),
            "order_id": "Order",
            "order_line_id": "Line",
            "recoverability_status": "Queue",
            "current_failure_status": "Breach status",
            "order_status": "Lifecycle",
            "risk_tier": "Tier",
            "resource_contested": "Contested",
            "time_risk_display": "Time outcome",
            "full_risk": st.column_config.ProgressColumn(
                "Full risk", min_value=0, max_value=1, format="percent"
            ),
            "overall_risk_display": "Overall outcome",
            "pathway_confidence": "Confidence",
            "dominant_attributed_pathway": "Dominant pathway",
            "top_probable_sub_root_cause": "Top sub-cause",
            "evidence_coverage": st.column_config.ProgressColumn(
                "Evidence", min_value=0, max_value=1, format="percent"
            ),
            "recommended_owner": "Owner",
            "action_status": "Action",
            "customer_id": "Customer",
            "sku_id": "SKU",
            "sku_name": "SKU name",
            "dc_id": "DC",
            "carrier_id": "Carrier",
            "lane": "Lane",
            "ordered_quantity": st.column_config.NumberColumn(
                "Ordered", format="%.0f"
            ),
            "expected_risky_quantity": st.column_config.NumberColumn(
                "Risky qty", format="%.1f"
            ),
            "value_at_risk": st.column_config.NumberColumn(
                "Value at risk", format="$%.0f"
            ),
        },
    )

    st.markdown("**Inspect an active order**")
    active_order_options = active.sort_values(
        ["resource_contested", "priority_risk", "order_value"],
        ascending=[False, False, False],
    )["order_id"].tolist()
    scenario_active_order = (
        selected_scenario["order_id"]
        if selected_scenario["tab"]
        in {
            "Prevent–Recover–Monitor Queue",
            "Actions, Decisions & Impact",
        }
        else None
    )
    risk_order_id = st.selectbox(
        "Active order ID",
        active_order_options,
        index=(
            active_order_options.index(scenario_active_order)
            if scenario_active_order in active_order_options
            else 0
        ),
    )
    risk_order_frame = active[active["order_id"] == risk_order_id]
    risk_order = risk_order_frame.iloc[0]
    time_outcome = (
        "Confirmed failure"
        if risk_order["current_time_failure_confirmed"]
        else f"{risk_order['model_time_probability']:.0%} predicted risk"
    )
    overall_outcome = (
        "OTIF failure confirmed"
        if risk_order["current_time_failure_confirmed"]
        else f"{risk_order['model_overall_probability']:.0%} predicted risk"
    )
    risk_order_metrics = st.columns(7)
    risk_order_metrics[0].metric("Selected order", risk_order["order_id"])
    risk_order_metrics[1].metric("Lifecycle", risk_order["order_status"])
    risk_order_metrics[2].metric(
        "Decision queue", risk_order["recoverability_status"]
    )
    risk_order_metrics[3].metric("Time outcome", time_outcome)
    risk_order_metrics[4].metric(
        "Full-delivery risk", f"{risk_order['model_full_probability']:.0%}"
    )
    risk_order_metrics[5].metric("Overall outcome", overall_outcome)
    risk_order_metrics[6].metric("Risk tier", str(risk_order["risk_tier"]))
    st.write(
        f"Promise remaining: **{risk_order['hours_to_promise']:.1f} hours** · "
        f"Ordered / allocated: **{risk_order['ordered_quantity']:.0f} / "
        f"{risk_order['allocated_quantity']:.0f}** · "
        f"Free stock at {risk_order['dc_id']}: "
        f"**{risk_order['free_stock']:.0f} units**"
    )
    st.caption(
        "Overall OTIF risk is predicted directly against the combined target "
        "Time Failure OR Full Failure and calibrated independently; branch "
        f"probabilities are not added or averaged. Test Brier score: "
        f"{risk_models['metrics']['overall_failure_brier']:.3f}."
    )

    st.markdown("**Probable operational pathways**")
    pathway_probabilities = pd.DataFrame(
        {
            "Pathway": [
                "Vendor / Procurement",
                "Inventory Availability",
                "DC / Warehouse",
                "Transportation / Carrier",
                "Customer Delivery",
            ],
            "Probability": [
                risk_order["vendor_pathway_probability"],
                risk_order["inventory_pathway_probability"],
                risk_order["dc_pathway_probability"],
                risk_order["transport_pathway_probability"],
                risk_order["customer_pathway_probability"],
            ],
        }
    ).sort_values("Probability", ascending=False)
    pathway_chart, pathway_summary = st.columns([3, 2])
    with pathway_chart:
        st.bar_chart(
            pathway_probabilities.set_index("Pathway"),
            horizontal=True,
        )
    with pathway_summary:
        pathway_metrics = st.columns(2)
        pathway_metrics[0].metric(
            "Bayesian time estimate", f"{risk_order['bn_time_risk']:.0%}"
        )
        pathway_metrics[1].metric(
            "Bayesian full estimate", f"{risk_order['bn_full_risk']:.0%}"
        )
        pathway_metrics[0].metric(
            "Evidence coverage", f"{risk_order['evidence_coverage']:.0%}"
        )
        pathway_metrics[1].metric(
            "Weighted support", f"{risk_order['historical_support']:.1f}"
        )
        st.metric("Pathway confidence", risk_order["pathway_confidence"])
    st.caption(
        f"Confirmed rule evidence: {risk_order['confirmed_rule_evidence']}. "
        "Pathway probabilities may overlap and do not sum to 100%; support is "
        "reported in weighted order-equivalents."
    )
    st.markdown("**Sub-root-cause probabilities**")
    subcause_rows = []
    for subcause, (display, cause) in SUBCAUSES.items():
        status = risk_order[f"{subcause}_status"]
        not_yet_observable = (
            status == "Unresolved"
            and risk_order["order_status"] in {"Open", "Allocated", "Ready to Ship"}
            and cause in {"transport", "customer"}
        )
        subcause_rows.append(
            {
                "Pathway": CAUSE_DISPLAY[cause],
                "Sub-root cause": display,
                "Rule status": (
                    "Rule-confirmed" if status == "Confirmed" else "Not confirmed"
                ),
                "Bayesian posterior": risk_order[
                    f"{subcause}_bayesian_probability"
                ],
                "Assessment": (
                    "Not yet observable"
                    if not_yet_observable
                    else status
                ),
                "Weighted support": risk_order[
                    f"{subcause}_historical_support"
                ],
                "Pathway confidence": risk_order[
                    f"{cause}_pathway_confidence"
                ],
            }
        )
    st.dataframe(
        pd.DataFrame(subcause_rows).sort_values(
            ["Rule status", "Bayesian posterior"],
            ascending=[True, False],
        ),
        hide_index=True,
        width="stretch",
        column_config={
            "Bayesian posterior": st.column_config.ProgressColumn(
                min_value=0,
                max_value=1,
                format="percent",
            ),
            "Weighted support": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    st.caption(f"Supporting evidence: {risk_order['supporting_evidence']}.")
    if risk_order["resource_contested"]:
        st.info(
            "Live-only allocation-conflict rule: **Stock committed elsewhere — "
            "Strongly supported.** Current free stock cannot cover competing "
            "high-risk demand. This is not a historically trained sub-cause."
        )
    else:
        st.caption(
            "Live-only allocation-conflict rule: Stock committed elsewhere — "
            "Not confirmed."
        )

    st.markdown("**Deterministic and observed evidence**")
    relevant_pos = risk_models["sources"]["purchase_orders"]
    relevant_pos = relevant_pos[
        relevant_pos["sku_id"].eq(risk_order["sku_id"])
        & relevant_pos["dc_id"].eq(risk_order["dc_id"])
        & (
            relevant_pos["promised_delivery_date"]
            <= risk_order["planned_ship_datetime"]
        )
        & relevant_pos["po_status"].ne("Cancelled")
    ].sort_values("promised_delivery_date")
    relevant_po = relevant_pos.iloc[-1] if not relevant_pos.empty else None
    evidence_rows = [
        {
            "Evidence": "Ordered → allocated",
            "Observed value": (
                f"{risk_order['ordered_quantity']:.0f} → "
                f"{risk_order['allocated_quantity']:.0f}"
            ),
            "Interpretation": (
                "Allocation shortage"
                if risk_order["allocated_quantity"] < risk_order["ordered_quantity"]
                else "Fully allocated"
            ),
        },
        {
            "Evidence": "DC workload / capacity",
            "Observed value": (
                f"{risk_order['scheduled_workload_ratio_ship_day']:.0%}"
            ),
            "Interpretation": (
                "Over capacity"
                if risk_order["scheduled_workload_ratio_ship_day"] > 1
                else "Within capacity"
            ),
        },
        {
            "Evidence": "Current free stock / safety stock",
            "Observed value": (
                f"{risk_order['free_stock']:.0f} / "
                f"{risk_order['safety_stock_quantity']:.0f}"
            ),
            "Interpretation": (
                "Below safety buffer"
                if risk_order["below_safety_stock"]
                else "Above safety buffer"
            ),
        },
        {
            "Evidence": "Delivery exception",
            "Observed value": risk_order["delivery_exception_code"],
            "Interpretation": "Currently observed source-system exception",
        },
    ]
    if relevant_po is not None:
        evidence_rows.extend(
            [
                {
                    "Evidence": "Relevant PO commitment",
                    "Observed value": (
                        f"{relevant_po['po_id']} due "
                        f"{relevant_po['promised_delivery_date']:%d %b %Y}"
                    ),
                    "Interpretation": "Promised before planned shipment",
                },
                {
                    "Evidence": "Actual PO receipt",
                    "Observed value": (
                        f"{relevant_po['actual_delivery_date']:%d %b %Y}"
                        if pd.notna(relevant_po["actual_delivery_date"])
                        and relevant_po["actual_delivery_date"] <= as_of
                        else "Not yet observed"
                    ),
                    "Interpretation": (
                        "Receipt currently observable"
                        if pd.notna(relevant_po["actual_delivery_date"])
                        and relevant_po["actual_delivery_date"] <= as_of
                        else "Pending or future evidence"
                    ),
                },
            ]
        )
    st.dataframe(
        pd.DataFrame(evidence_rows),
        hide_index=True,
        width="stretch",
    )

    st.markdown("**Operational chronology**")
    timeline_rows = [
        {
            "Timestamp": risk_order["order_datetime"],
            "Event": "Customer order received",
            "Role": "Demand origin",
        },
        {
            "Timestamp": risk_order["planned_ship_datetime"],
            "Event": "Planned shipment deadline",
            "Role": "Operational commitment",
        },
        {
            "Timestamp": risk_order["promised_window_end"],
            "Event": "Customer promise deadline",
            "Role": "Service commitment",
        },
        {
            "Timestamp": as_of,
            "Event": "Current scoring snapshot",
            "Role": risk_order["current_failure_status"],
        },
    ]
    if relevant_po is not None:
        timeline_rows.append(
            {
                "Timestamp": relevant_po["promised_delivery_date"],
                "Event": f"{relevant_po['po_id']} expected",
                "Role": "Potential upstream supply event",
            }
        )
        if (
            pd.notna(relevant_po["actual_delivery_date"])
            and relevant_po["actual_delivery_date"] <= as_of
        ):
            timeline_rows.append(
                {
                    "Timestamp": relevant_po["actual_delivery_date"],
                    "Event": f"{relevant_po['po_id']} received",
                    "Role": "Observed inbound event",
                }
            )
    for timestamp, event, role in [
        (
            risk_order["ready_to_ship_datetime"],
            "Order ready to ship",
            "DC execution event",
        ),
        (
            risk_order["actual_ship_datetime"],
            "Shipment dispatched",
            "Transportation handoff",
        ),
    ]:
        if pd.notna(timestamp) and timestamp <= as_of:
            timeline_rows.append(
                {"Timestamp": timestamp, "Event": event, "Role": role}
            )
    timeline = pd.DataFrame(timeline_rows).sort_values("Timestamp")
    st.dataframe(
        timeline,
        hide_index=True,
        width="stretch",
        column_config={
            "Timestamp": st.column_config.DatetimeColumn(
                format="DD MMM YYYY, HH:mm"
            )
        },
    )
    material_causes = [
        (display, risk_order[f"{subcause}_status"])
        for subcause, (display, _) in SUBCAUSES.items()
        if risk_order[f"{subcause}_status"] in {"Confirmed", "Probable"}
    ]
    originating_cause = (
        material_causes[0][0] if material_causes else "Unresolved"
    )
    contributing_mechanisms = (
        " · ".join(display for display, _ in material_causes[1:])
        if len(material_causes) > 1
        else "None identified"
    )
    cause_roles = pd.DataFrame(
        [
            {
                "Role": "Originating cause based on operational chronology",
                "Assessment": originating_cause,
            },
            {
                "Role": "Contributing mechanisms",
                "Assessment": contributing_mechanisms,
            },
            {
                "Role": "Downstream failure event",
                "Assessment": risk_order["current_failure_status"],
            },
            {
                "Role": "Unresolved factors",
                "Assessment": (
                    f"{sum(risk_order[f'{key}_status'] == 'Unresolved' for key in SUBCAUSES)} "
                    "sub-causes remain unresolved or not yet observable"
                ),
            },
        ]
    )
    st.dataframe(cause_roles, hide_index=True, width="stretch")
    st.markdown("**Confidence and trust**")
    trust = pd.DataFrame(
        [
            {
                "Evidence coverage": f"{risk_order['evidence_coverage']:.0%}",
                "Comparable support": (
                    f"{risk_order['historical_support']:.1f} weighted orders"
                ),
                "Pathway confidence": risk_order["pathway_confidence"],
                "Attribution confidence": risk_order[
                    "attribution_confidence"
                ],
                "Model disagreement": (
                    "Yes" if risk_order["model_disagreement"] else "No"
                ),
                "OOD features": int(
                    risk_order["out_of_distribution_feature_count"]
                ),
                "Model version": risk_order["model_version"],
                "Scoring timestamp": risk_order["scoring_datetime"],
            }
        ]
    )
    st.dataframe(
        trust,
        hide_index=True,
        width="stretch",
        column_config={
            "Scoring timestamp": st.column_config.DatetimeColumn(
                format="DD MMM YYYY, HH:mm"
            )
        },
    )
    if risk_order["out_of_distribution_feature_count"] > 0:
        st.warning(
            f"Out-of-distribution warning: "
            f"{int(risk_order['out_of_distribution_feature_count'])} features "
            f"fall outside training 1st/99th percentile bounds — "
            f"{risk_order['out_of_distribution_features']}."
        )
    if risk_order["historical_support"] < 10:
        st.warning(
            f"Comparable historical support is only "
            f"{risk_order['historical_support']:.1f} weighted order-equivalents "
            "— sparse evidence; smoothed stage-level fallback applies."
        )
    st.caption(
        f"Evidence coverage is {risk_order['evidence_coverage']:.0%} of evidence "
        "currently observable and relevant at this lifecycle stage."
    )
    if risk_order["model_disagreement"]:
        st.warning(
            "Model disagreement: XGBoost and Bayesian outcome estimates differ "
            "materially. Pathway confidence is reduced rather than averaging them.",
            icon="⚖️",
        )

    st.markdown("**Attributed OTIF risk**")
    attribution = pd.DataFrame(
        {
            "Component": [
                "Vendor / Procurement",
                "Inventory Availability",
                "DC / Warehouse",
                "Transportation / Carrier",
                "Customer Delivery",
                "Healthy baseline / unexplained",
                "Deterministic overdue override",
            ],
            "Risk contribution": [
                risk_order["overall_vendor_risk_contribution"],
                risk_order["overall_inventory_risk_contribution"],
                risk_order["overall_dc_risk_contribution"],
                risk_order["overall_transport_risk_contribution"],
                risk_order["overall_customer_risk_contribution"],
                risk_order["overall_baseline_unexplained_risk"],
                risk_order["overall_deterministic_override_residual"],
            ],
        }
    )
    attribution_details = pd.DataFrame(
        [
            {
                "Component": "Vendor / Procurement",
                "Involvement probability": risk_order[
                    "vendor_pathway_probability"
                ],
                "Attributable risk points": 100
                * risk_order["overall_vendor_risk_contribution"],
                "Share of explainable risk": risk_order[
                    "overall_vendor_attribution_share"
                ],
            },
            {
                "Component": "Inventory Availability",
                "Involvement probability": risk_order[
                    "inventory_pathway_probability"
                ],
                "Attributable risk points": 100
                * risk_order["overall_inventory_risk_contribution"],
                "Share of explainable risk": risk_order[
                    "overall_inventory_attribution_share"
                ],
            },
            {
                "Component": "DC / Warehouse",
                "Involvement probability": risk_order["dc_pathway_probability"],
                "Attributable risk points": 100
                * risk_order["overall_dc_risk_contribution"],
                "Share of explainable risk": risk_order[
                    "overall_dc_attribution_share"
                ],
            },
            {
                "Component": "Transportation / Carrier",
                "Involvement probability": risk_order[
                    "transport_pathway_probability"
                ],
                "Attributable risk points": 100
                * risk_order["overall_transport_risk_contribution"],
                "Share of explainable risk": risk_order[
                    "overall_transport_attribution_share"
                ],
            },
            {
                "Component": "Customer Delivery",
                "Involvement probability": risk_order[
                    "customer_pathway_probability"
                ],
                "Attributable risk points": 100
                * risk_order["overall_customer_risk_contribution"],
                "Share of explainable risk": risk_order[
                    "overall_customer_attribution_share"
                ],
            },
            {
                "Component": "Healthy baseline / unexplained",
                "Involvement probability": None,
                "Attributable risk points": 100
                * risk_order["overall_baseline_unexplained_risk"],
                "Share of explainable risk": None,
            },
            {
                "Component": "Deterministic breach override",
                "Involvement probability": None,
                "Attributable risk points": 100
                * risk_order["overall_deterministic_override_residual"],
                "Share of explainable risk": None,
            },
            {
                "Component": "Total OTIF risk",
                "Involvement probability": None,
                "Attributable risk points": 100 * risk_order["overall_risk"],
                "Share of explainable risk": 1.0,
            },
        ]
    )
    st.dataframe(
        attribution_details,
        hide_index=True,
        width="stretch",
        column_config={
            "Involvement probability": st.column_config.NumberColumn(
                format="percent"
            ),
            "Attributable risk points": st.column_config.NumberColumn(
                format="%.1f"
            ),
            "Share of explainable risk": st.column_config.NumberColumn(
                format="percent"
            ),
        },
    )
    st.bar_chart(attribution.set_index("Component"), horizontal=True)
    st.caption(
        f"All components reconcile to {risk_order['overall_risk']:.1%} overall "
        "risk. Involvement probability asks whether a pathway is present; "
        "attributable risk measures how many risk points it contributes. "
        "Negative pathway contributions are protective and remain visible."
    )

    if risk_order["resource_contested"]:
        st.warning(
            f"Contested resource: {risk_order['competing_orders']:.0f} high-risk "
            f"orders need {risk_order['unallocated_demand']:.0f} unallocated units "
            f"of {risk_order['sku_id']} at {risk_order['dc_id']}, exceeding free "
            f"stock by {risk_order['uncovered_units']:.0f} units.",
            icon="⚠️",
        )

    st.markdown("**Why the models raised risk**")
    if risk_order["hours_to_promise"] < 0:
        st.info(
            "Current Time Failure: **Confirmed.** Full-delivery risk remains "
            f"{risk_order['model_full_probability']:.0%}. Recovery intervention "
            "is required. TreeSHAP below explains the pre-breach model forecast, "
            "not the deterministic confirmation."
        )
    time_factors = explain_active_order(
        risk_order_frame, risk_models, as_of, "time_failure"
    )
    full_factors = explain_active_order(
        risk_order_frame, risk_models, as_of, "full_failure"
    )
    time_explanation, full_explanation = st.columns(2)
    with time_explanation:
        st.markdown("**Time-risk factors**")
        st.dataframe(
            time_factors,
            hide_index=True,
            width="stretch",
            column_config={
                "Actual value": st.column_config.NumberColumn(format="%.3f"),
                "Healthy benchmark": st.column_config.NumberColumn(format="%.3f"),
                "Model impact": st.column_config.NumberColumn(format="+%.3f"),
            },
        )
    with full_explanation:
        st.markdown("**Full-risk factors**")
        st.dataframe(
            full_factors,
            hide_index=True,
            width="stretch",
            column_config={
                "Actual value": st.column_config.NumberColumn(format="%.3f"),
                "Healthy benchmark": st.column_config.NumberColumn(format="%.3f"),
                "Model impact": st.column_config.NumberColumn(format="+%.3f"),
            },
        )
    st.caption(
        "TreeSHAP is shown separately for Time and Full. Positive log-odds "
        "contributions are risk drivers; negative values are protective. "
        "Predictive explanation is not proof of causality."
    )

    target_pathway = action_pathway(risk_order)
    post_action_risk = (
        None
        if risk_order["current_time_failure_confirmed"]
        else estimate_post_action_risk(
            risk_order_frame,
            risk_models,
            as_of,
            target_pathway,
        )
    )
    risk_actions = build_action_package(
        risk_order,
        post_action_risk,
        as_of,
    )
    st.markdown("**Order impact and action narrative**")
    impact_columns = st.columns(5)
    impact_columns[0].metric(
        "Order value at risk", format_currency(risk_order["value_at_risk"])
    )
    impact_columns[1].metric(
        "Order lost revenue estimate",
        format_currency(risk_order["estimated_lost_revenue"]),
    )
    impact_columns[2].metric(
        "Order penalty exposure",
        format_currency(risk_order["penalty_exposure"]),
    )
    impact_columns[3].metric(
        "Order risky quantity",
        f"{risk_order['expected_risky_quantity']:.1f}",
    )
    impact_columns[4].metric(
        "Days to promise", f"{risk_order['lead_time_days']:.1f}"
    )
    st.markdown(
        build_order_narrative(
            risk_order,
            risk_actions.iloc[0]["Recommended action"],
        )
    )
    st.caption(
        "The narrative is a fixed disclosed template, not an LLM call. Financial "
        "figures remain separate and use the same assumptions shown in the "
        "portfolio impact view."
    )

    st.markdown("**Recommended next actions**")
    st.dataframe(
        risk_actions,
        hide_index=True,
        width="stretch",
        column_config={
            "Decision deadline": st.column_config.DatetimeColumn(
                format="DD MMM YYYY, HH:mm"
            ),
            "Current model risk": st.column_config.NumberColumn(
                format="percent"
            ),
            "Expected post-action risk": st.column_config.NumberColumn(
                format="percent"
            ),
            "Expected risk reduction": st.column_config.NumberColumn(
                format="percent"
            ),
            "Expected value protected": st.column_config.NumberColumn(
                format="$%.0f"
            ),
        },
    )
    st.caption(
        risk_actions.iloc[0]["Estimate label"]
        + ". Recommendations require human approval."
    )

    with st.expander("Portfolio resource conflicts"):
        st.dataframe(
            contested_resources.sort_values(
                ["uncovered_units", "competing_orders"], ascending=False
            ),
            hide_index=True,
            width="stretch",
        )

with order360_tab:
    st.subheader("Order 360: Predict, Diagnose, Explain and Attribute")
    order360_metrics = st.columns(7)
    order360_metrics[0].metric("Order", risk_order["order_id"])
    order360_metrics[1].metric("Lifecycle", risk_order["order_status"])
    order360_metrics[2].metric(
        "Queue", risk_order["recoverability_status"]
    )
    order360_metrics[3].metric("Time outcome", time_outcome)
    order360_metrics[4].metric(
        "Full risk", f"{risk_order['model_full_probability']:.0%}"
    )
    order360_metrics[5].metric("Overall outcome", overall_outcome)
    order360_metrics[6].metric("Tier", str(risk_order["risk_tier"]))
    if risk_order["current_time_failure_confirmed"]:
        st.error(
            "Current Time Failure: Confirmed. Full-delivery risk remains "
            f"{risk_order['model_full_probability']:.0%}. Recovery intervention "
            "is required."
        )
    else:
        st.success(
            f"Pre-breach intervention window: "
            f"{risk_order['hours_to_promise']:.1f} hours to promise."
        )
    st.markdown(
        build_order_narrative(
            risk_order,
            risk_actions.iloc[0]["Recommended action"],
        )
    )

    chronology_view, evidence_view = st.columns(2)
    with chronology_view:
        st.markdown("**Operational event timeline**")
        st.dataframe(
            timeline,
            hide_index=True,
            width="stretch",
            column_config={
                "Timestamp": st.column_config.DatetimeColumn(
                    format="DD MMM YYYY, HH:mm"
                )
            },
        )
    with evidence_view:
        st.markdown("**Direct operational evidence**")
        st.dataframe(
            pd.DataFrame(evidence_rows),
            hide_index=True,
            width="stretch",
        )

    pathway_view, subcause_view = st.columns([2, 3])
    with pathway_view:
        st.markdown("**Bayesian pathway involvement**")
        st.dataframe(
            pathway_probabilities,
            hide_index=True,
            width="stretch",
            column_config={
                "Probability": st.column_config.ProgressColumn(
                    min_value=0,
                    max_value=1,
                    format="percent",
                )
            },
        )
        st.caption("Pathway probabilities overlap and do not sum to 100%.")
    with subcause_view:
        st.markdown("**Sub-root causes: rules versus probability**")
        st.dataframe(
            pd.DataFrame(subcause_rows).sort_values(
                ["Rule status", "Bayesian posterior"],
                ascending=[True, False],
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "Bayesian posterior": st.column_config.ProgressColumn(
                    min_value=0,
                    max_value=1,
                    format="percent",
                ),
                "Weighted support": st.column_config.NumberColumn(
                    format="%.1f"
                ),
            },
        )

    st.markdown("**Non-overlapping pathway attribution**")
    st.dataframe(
        attribution_details,
        hide_index=True,
        width="stretch",
        column_config={
            "Involvement probability": st.column_config.NumberColumn(
                format="percent"
            ),
            "Attributable risk points": st.column_config.NumberColumn(
                format="%.1f"
            ),
            "Share of explainable risk": st.column_config.NumberColumn(
                format="percent"
            ),
        },
    )

    order360_time_shap, order360_full_shap = st.columns(2)
    with order360_time_shap:
        st.markdown("**Time-model drivers and mitigants**")
        st.dataframe(
            time_factors,
            hide_index=True,
            width="stretch",
        )
    with order360_full_shap:
        st.markdown("**Full-model drivers and mitigants**")
        st.dataframe(
            full_factors,
            hide_index=True,
            width="stretch",
        )

    trust_view, action_view = st.columns(2)
    with trust_view:
        st.markdown("**Confidence and trust**")
        st.dataframe(trust, hide_index=True, width="stretch")
    with action_view:
        st.markdown("**Recommended action and what-if**")
        st.dataframe(
            risk_actions,
            hide_index=True,
            width="stretch",
        )
        st.caption(risk_actions.iloc[0]["Estimate label"])

with decisions_tab:
    st.subheader("Actions, decisions and business impact")
    action = risk_actions.iloc[0]
    action_metrics = st.columns(6)
    action_metrics[0].metric("Selected order", risk_order["order_id"])
    action_metrics[1].metric("Priority", action["Priority"])
    action_metrics[2].metric("Proposed owner", action["Action owner"])
    action_metrics[3].metric("Feasibility", action["Feasibility"])
    action_metrics[4].metric(
        "Expected risk reduction",
        (
            f"{action['Expected risk reduction']:.0%}"
            if pd.notna(action["Expected risk reduction"])
            else "Not estimated"
        ),
    )
    action_metrics[5].metric(
        "Expected value protected",
        (
            format_compact_currency(action["Expected value protected"])
            if pd.notna(action["Expected value protected"])
            else "Not estimated"
        ),
    )
    st.dataframe(
        risk_actions,
        hide_index=True,
        width="stretch",
        column_config={
            "Decision deadline": st.column_config.DatetimeColumn(
                format="DD MMM YYYY, HH:mm"
            ),
            "Current model risk": st.column_config.NumberColumn(
                format="percent"
            ),
            "Expected post-action risk": st.column_config.NumberColumn(
                format="percent"
            ),
            "Expected risk reduction": st.column_config.NumberColumn(
                format="percent"
            ),
            "Expected value protected": st.column_config.NumberColumn(
                format="$%.0f"
            ),
        },
    )
    st.caption(
        f"{action['Estimate label']}. Expected improvement is generated by "
        f"moving the {action['Pathway changed']} feature group to its learned "
        "healthy benchmark and rescoring the calibrated model."
    )

    st.markdown("**Record planner decision**")
    owner_options = [
        "Planner",
        "Procurement",
        "Inventory Planner",
        "DC / Warehouse Operations",
        "Transportation",
        "Customer Service",
        "Model Governance",
    ]
    default_owner = (
        owner_options.index(action["Action owner"])
        if action["Action owner"] in owner_options
        else 0
    )
    with st.form("decision_form"):
        decision = st.selectbox(
            "Planner decision",
            ["Approved", "Modified", "Rejected", "Deferred"],
        )
        assigned_owner = st.selectbox(
            "Assign owner",
            owner_options,
            index=default_owner,
        )
        deadline_date = st.date_input(
            "Decision deadline date",
            value=pd.Timestamp(action["Decision deadline"]).date(),
        )
        deadline_time = st.time_input(
            "Decision deadline time",
            value=pd.Timestamp(action["Decision deadline"]).time(),
        )
        modified_action = st.text_area(
            "Modified / executed action",
            placeholder="Required when modifying the recommendation",
        )
        override_reason = st.text_area(
            "Override or decision reason",
            placeholder="Explain modifications, rejection or deferral",
        )
        execution_status = st.selectbox(
            "Execution status",
            ["Not executed", "In progress", "Executed", "Outcome pending"],
        )
        final_outcome = st.selectbox(
            "Final OTIF outcome",
            [
                "Not yet known",
                "OTIF success",
                "Time failure",
                "Full failure",
                "Time and full failure",
            ],
        )
        impact_known = st.checkbox("Realized financial impact is known")
        realized_impact = st.number_input(
            "Realized value protected / loss avoided",
            min_value=0.0,
            value=0.0,
            disabled=not impact_known,
        )
        submit_decision = st.form_submit_button("Record decision")
    if submit_decision:
        decision_deadline = pd.Timestamp.combine(
            deadline_date,
            deadline_time,
        )
        decision_ledger = record_decision(
            DATA_DIR / "outputs",
            risk_order,
            action,
            decision,
            assigned_owner,
            decision_deadline,
            modified_action,
            override_reason,
            execution_status,
            "" if final_outcome == "Not yet known" else final_outcome,
            realized_impact if impact_known else None,
        )
        st.success(
            f"Decision recorded for {risk_order['order_line_id']}: {decision}."
        )

    decision_ledger = load_decision_ledger(DATA_DIR / "outputs")
    recommended_alerts = int(active_portfolio["overall_alert"].sum())
    decided_alerts = (
        decision_ledger["alert_id"].nunique()
        if not decision_ledger.empty
        else 0
    )
    executed_actions = (
        decision_ledger["execution_status"].eq("Executed").sum()
        if not decision_ledger.empty
        else 0
    )
    positive_actions = (
        pd.to_numeric(
            decision_ledger["impact_realized"],
            errors="coerce",
        ).gt(0).sum()
        if not decision_ledger.empty
        else 0
    )
    decision_metrics = st.columns(4)
    decision_metrics[0].metric(
        "Recommended alerts", format_integer(recommended_alerts)
    )
    decision_metrics[1].metric(
        "Decisions recorded", format_integer(decided_alerts)
    )
    decision_metrics[2].metric(
        "Actions executed", format_integer(executed_actions)
    )
    decision_metrics[3].metric(
        "Positive observed outcomes", format_integer(positive_actions)
    )
    pilot_scorecard = pd.DataFrame(
        [
            {
                "KPI": "Alert-to-action conversion",
                "Baseline / target": "Pilot target: establish",
                "Actual": (
                    decided_alerts / recommended_alerts
                    if recommended_alerts
                    else 0
                ),
                "Status": (
                    "Measured from decision ledger"
                    if decided_alerts
                    else "Awaiting pilot decisions"
                ),
            },
            {
                "KPI": "Recommendation success",
                "Baseline / target": "Pilot target: establish",
                "Actual": (
                    positive_actions / executed_actions
                    if executed_actions
                    else None
                ),
                "Status": (
                    "Measured from observed impact"
                    if executed_actions
                    else "Awaiting executed actions"
                ),
            },
            {
                "KPI": "OTIF uplift",
                "Baseline / target": "Requires matched baseline",
                "Actual": None,
                "Status": "Not yet measurable",
            },
            {
                "KPI": "Contested-order resolution",
                "Baseline / target": "Requires final outcomes",
                "Actual": None,
                "Status": "Not yet measurable",
            },
        ]
    )
    st.markdown("**Pilot decision scorecard**")
    st.dataframe(
        pilot_scorecard,
        hide_index=True,
        width="stretch",
        column_config={
            "Actual": st.column_config.NumberColumn(format="percent")
        },
    )
    st.markdown("**Decision ledger**")
    if decision_ledger.empty:
        st.info(
            "No planner decisions recorded yet. Model-based expected value is "
            "not presented as realized impact."
        )
    else:
        st.dataframe(
            decision_ledger.sort_values(
                "decision_timestamp",
                ascending=False,
            ),
            hide_index=True,
            width="stretch",
        )
        st.download_button(
            "Download decision_ledger.csv",
            decision_ledger.to_csv(index=False),
            file_name="decision_ledger.csv",
            mime="text/csv",
        )

with hotspot_tab:
    st.subheader("Portfolio hotspots and business impact")
    at_risk = active[active["overall_alert"]]
    at_risk_orders = at_risk["order_id"].nunique()
    at_risk_order_value = at_risk["order_value"].sum()
    portfolio_value_at_risk = active["value_at_risk"].sum()
    expected_risky_quantity = active["expected_risky_quantity"].sum()
    lost_revenue = active["estimated_lost_revenue"].sum()
    penalty_exposure = active["penalty_exposure"].sum()

    latest_delivery = delivered["actual_delivery_datetime"].max()
    current_period = delivered[
        delivered["actual_delivery_datetime"] > latest_delivery - pd.Timedelta(days=30)
    ]
    prior_period = delivered[
        (
            delivered["actual_delivery_datetime"]
            > latest_delivery - pd.Timedelta(days=60)
        )
        & (
            delivered["actual_delivery_datetime"]
            <= latest_delivery - pd.Timedelta(days=30)
        )
    ]
    current_otif = current_period["otif_success"].mean()
    prior_otif = prior_period["otif_success"].mean()
    service_trend = current_otif - prior_otif

    impact_metrics = st.columns(6)
    impact_metrics[0].metric("Forecast at-risk orders", format_integer(at_risk_orders))
    impact_metrics[1].metric(
        "At-risk order value", format_currency(at_risk_order_value)
    )
    impact_metrics[2].metric(
        "Probability-weighted value at risk",
        format_currency(portfolio_value_at_risk),
    )
    impact_metrics[3].metric(
        "Estimated lost revenue", format_currency(lost_revenue)
    )
    impact_metrics[4].metric(
        "Pilot penalty exposure", format_currency(penalty_exposure)
    )
    impact_metrics[5].metric(
        "30-day realized OTIF",
        f"{current_otif:.1%}",
        delta=f"{service_trend:+.1%} vs prior 30d",
    )
    st.caption(
        f"Expected risky quantity: {expected_risky_quantity:,.0f} units. "
        f"Lost revenue uses a disclosed {CONVERSION_LOSS_RATE:.0%} conversion-loss "
        f"assumption; penalty exposure uses a disclosed {PENALTY_RATE:.0%} pilot rate."
    )

    st.markdown("**Highest-priority network hotspots**")
    hotspot_cards = st.columns(5)
    top_sku = entity_rollups["sku"].iloc[0]
    top_vendor = entity_rollups["vendor"].iloc[0]
    top_dc = entity_rollups["dc"].iloc[0]
    top_lane = entity_rollups["lane"].iloc[0]
    top_customer = entity_rollups["customer"].iloc[0]
    hotspot_cards[0].metric(
        "Top SKU",
        top_sku["sku_id"],
        delta=(
            f"{top_sku['Expected risky quantity']:,.0f} risky units · "
            f"{format_compact_currency(top_sku['Value at risk'])}"
        ),
        delta_color="off",
    )
    hotspot_cards[1].metric(
        "Top vendor",
        top_vendor["vendor_id"],
        delta=(
            f"{top_vendor['Vendor attributed exposure']:.1f} attributed lines · "
            f"{top_vendor['Average contribution']:.0%} intensity"
        ),
        delta_color="off",
    )
    hotspot_cards[2].metric(
        "Top DC",
        top_dc["dc_id"],
        delta=(
            f"{top_dc['DC attributed exposure']:.1f} attributed lines · "
            f"{top_dc['Overloaded open lines']:.0f} overloaded"
        ),
        delta_color="off",
    )
    hotspot_cards[3].metric(
        "Top carrier lane",
        f"{top_lane['dc_id']} · {top_lane['carrier_id']}",
        delta=(
            f"{top_lane['Expected transport late lines']:.1f} expected late · "
            f"{top_lane['Historical lane on-time rate']:.0%} history"
        ),
        delta_color="off",
    )
    hotspot_cards[4].metric(
        "Top customer exposure",
        top_customer["customer_id"],
        delta=(
            f"{format_compact_currency(top_customer['Value at risk'])} portfolio · "
            f"{top_customer['Customer-caused exposure']:.1f} caused"
        ),
        delta_color="off",
    )

    st.markdown("**Absolute exposure versus normalized intensity**")
    matrix_entity = st.selectbox(
        "Priority matrix entity",
        ["SKUs", "Vendors", "DCs", "Carrier lanes", "Customers"],
    )
    if matrix_entity == "SKUs":
        matrix = entity_rollups["sku"].rename(
            columns={
                "sku_id": "Entity",
                "Average risk": "Risk intensity",
                "Value at risk": "Absolute exposure",
                "Expected risky quantity": "Exposure size",
            }
        )
    elif matrix_entity == "Vendors":
        matrix = entity_rollups["vendor"].rename(
            columns={
                "vendor_id": "Entity",
                "Average contribution": "Risk intensity",
                "Vendor value at risk": "Absolute exposure",
                "Vendor attributed exposure": "Exposure size",
            }
        )
    elif matrix_entity == "DCs":
        matrix = entity_rollups["dc"].rename(
            columns={
                "dc_id": "Entity",
                "Average risk": "Risk intensity",
                "Value at risk": "Absolute exposure",
                "DC attributed exposure": "Exposure size",
            }
        )
    elif matrix_entity == "Carrier lanes":
        matrix = entity_rollups["lane"].assign(
            Entity=lambda frame: (
                frame["dc_id"].astype(str)
                + " · "
                + frame["carrier_id"].astype(str)
                + " · "
                + frame["destination_pincode"].astype(str)
            )
        ).rename(
            columns={
                "Average risk": "Risk intensity",
                "Time value at risk": "Absolute exposure",
                "Expected transport late lines": "Exposure size",
            }
        )
    else:
        matrix = entity_rollups["customer"].rename(
            columns={
                "customer_id": "Entity",
                "Average risk": "Risk intensity",
                "Value at risk": "Absolute exposure",
                "Expected risky lines": "Exposure size",
            }
        )
    st.scatter_chart(
        matrix,
        x="Risk intensity",
        y="Absolute exposure",
        size="Exposure size",
    )
    st.caption(
        "Upper-right entities combine high absolute exposure with high normalized "
        "risk intensity; bubble size uses the entity-specific primary metric."
    )

    sku_hotspots, vendor_hotspots, dc_hotspots, lane_hotspots, customer_hotspots = (
        st.tabs(["SKUs", "Vendors", "DCs", "Carrier lanes", "Customers"])
    )
    currency_columns = {
        column: st.column_config.NumberColumn(format="$%.2f")
        for column in [
            "Value at risk",
            "Time value at risk",
            "Full value at risk",
            "Vendor value at risk",
        ]
    }
    risk_columns = {
        column: st.column_config.NumberColumn(format="percent")
        for column in [
            "Average risk",
            "Maximum risk",
            "Alert share",
            "Average contribution",
            "Maximum contribution",
            "Historical lane on-time rate",
        ]
    }
    with sku_hotspots:
        sku_top = entity_rollups["sku"].head(10)
        st.bar_chart(
            sku_top.set_index("sku_id")["Expected risky quantity"],
            horizontal=True,
        )
        st.dataframe(
            entity_rollups["sku"][
                [
                    "sku_id",
                    "sku_name",
                    "category",
                    "Open lines",
                    "Expected risky lines",
                    "Expected risky quantity",
                    "Value at risk",
                    "Average risk",
                    "Maximum risk",
                    "Dominant attributed pathway",
                    "Confidence",
                ]
            ],
            hide_index=True,
            width="stretch",
            column_config={**currency_columns, **risk_columns},
        )
    with vendor_hotspots:
        vendor_top = entity_rollups["vendor"].head(10)
        st.bar_chart(
            vendor_top.set_index("vendor_id")["Vendor attributed exposure"],
            horizontal=True,
        )
        st.dataframe(
            entity_rollups["vendor"][
                [
                    "vendor_id",
                    "vendor_name",
                    "vendor_region",
                    "Linked lines",
                    "Vendor attributed exposure",
                    "Vendor value at risk",
                    "Average contribution",
                    "Maximum contribution",
                    "Time-risk exposure",
                    "Full-risk exposure",
                    "Confidence",
                ]
            ],
            hide_index=True,
            width="stretch",
            column_config={**currency_columns, **risk_columns},
        )
        st.caption(
            "Vendor exposure uses positive Vendor Shapley contribution × "
            "line-specific relevant-PO dependency share."
        )
    with dc_hotspots:
        dc_top = entity_rollups["dc"].head(10)
        st.bar_chart(
            dc_top.set_index("dc_id")["DC attributed exposure"],
            horizontal=True,
        )
        st.dataframe(
            entity_rollups["dc"][
                [
                    "dc_id",
                    "dc_name",
                    "Open lines",
                    "DC attributed exposure",
                    "Value at risk",
                    "Average risk",
                    "Maximum risk",
                    "Overloaded open lines",
                    "Backlog exposure",
                    "Confidence",
                ]
            ],
            hide_index=True,
            width="stretch",
            column_config={**currency_columns, **risk_columns},
        )
    with lane_hotspots:
        lane_top = entity_rollups["lane"].head(10).copy()
        lane_top["Lane"] = (
            lane_top["dc_id"].astype(str)
            + " · "
            + lane_top["carrier_id"].astype(str)
            + " · "
            + lane_top["destination_pincode"].astype(str)
        )
        st.bar_chart(
            lane_top.set_index("Lane")["Expected transport late lines"],
            horizontal=True,
        )
        st.dataframe(
            entity_rollups["lane"][
                [
                    "dc_id",
                    "carrier_id",
                    "destination_pincode",
                    "Open lines",
                    "Expected transport late lines",
                    "Shipped open lines",
                    "Historical lane on-time rate",
                    "Time value at risk",
                    "Average risk",
                    "Maximum risk",
                    "Confidence",
                ]
            ],
            hide_index=True,
            width="stretch",
            column_config={**currency_columns, **risk_columns},
        )
    with customer_hotspots:
        customer_top = entity_rollups["customer"].head(10)
        customer_portfolio_chart, customer_cause_chart = st.columns(2)
        with customer_portfolio_chart:
            st.caption("Portfolio exposure")
            st.bar_chart(
                customer_top.set_index("customer_id")["Value at risk"],
                horizontal=True,
            )
        with customer_cause_chart:
            st.caption("Customer-caused exposure")
            st.bar_chart(
                customer_top.set_index("customer_id")[
                    "Customer-caused exposure"
                ],
                horizontal=True,
            )
        st.dataframe(
            entity_rollups["customer"][
                [
                    "customer_id",
                    "Open lines",
                    "Expected risky lines",
                    "Expected risky quantity",
                    "Value at risk",
                    "Customer-caused exposure",
                    "Average risk",
                    "Maximum risk",
                    "Alert share",
                    "Confidence",
                ]
            ],
            hide_index=True,
            width="stretch",
            column_config={**currency_columns, **risk_columns},
        )
        st.caption(
            "Portfolio exposure and customer-caused attribution are intentionally "
            "separate; high customer value at risk does not imply customer fault."
        )
    st.caption(
        "Overall exposure is calculated from calibrated OTIF probability. "
        "Pathway exposure uses positive counterfactual Shapley contributions, "
        "so interactions are fairly allocated without double-counting."
    )
    with st.expander("Persisted output tables"):
        output_metrics = st.columns(2)
        output_metrics[0].metric(
            "Open-order prediction rows",
            format_integer(len(open_order_predictions)),
        )
        output_metrics[1].metric(
            "Entity risk-score rows",
            format_integer(len(entity_risk_scores)),
        )
        st.download_button(
            "Download open_order_predictions.csv",
            open_order_predictions.to_csv(index=False),
            file_name="open_order_predictions.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download entity_risk_scores.csv",
            entity_risk_scores.to_csv(index=False),
            file_name="entity_risk_scores.csv",
            mime="text/csv",
        )
        st.caption(
            "The same files are persisted under outputs/ with scoring timestamp "
            f"{as_of} and model version {risk_models['model_version']}."
        )

with hotspot_tab:
    st.subheader("Inventory network pressure")
    active_demand = (
        active.groupby(["sku_id", "dc_id"], as_index=False)
        .agg(
            open_lines=("order_line_id", "nunique"),
            open_demand=("ordered_quantity", "sum"),
            allocation_gap=("quantity_gap", "sum"),
            expected_risky_quantity=("expected_risky_quantity", "sum"),
            value_at_risk=("value_at_risk", "sum"),
        )
    )
    contested_keys = contested_resources[["sku_id", "dc_id"]].assign(
        contested=True
    )
    inventory_display = (
        filtered_inventory.merge(
            active_demand,
            on=["sku_id", "dc_id"],
            how="left",
        )
        .merge(
            contested_keys,
            on=["sku_id", "dc_id"],
            how="left",
        )
        .fillna(
            {
                "open_lines": 0,
                "open_demand": 0,
                "allocation_gap": 0,
                "expected_risky_quantity": 0,
                "value_at_risk": 0,
            }
        )
        .infer_objects(copy=False)
    )
    inventory_display["contested"] = inventory_display["contested"].eq(True)
    inventory_display["reserved_stock_ratio"] = (
        inventory_display["reserved_quantity"]
        / inventory_display["stock_on_hand_quantity"].replace(0, pd.NA)
    )
    inventory_display["free_stock_coverage"] = (
        inventory_display["free_stock"]
        / inventory_display["open_demand"].replace(0, pd.NA)
    )
    inventory_display["pressure_status"] = "Healthy"
    inventory_display.loc[
        inventory_display["reserved_stock_ratio"].ge(0.75),
        "pressure_status",
    ] = "Medium"
    inventory_display.loc[
        inventory_display["below_safety_stock"]
        | inventory_display["free_stock_coverage"].lt(1),
        "pressure_status",
    ] = "High"
    inventory_display.loc[
        (
            inventory_display["free_stock"].le(0)
            & inventory_display["open_demand"].gt(0)
        )
        | inventory_display["contested"],
        "pressure_status",
    ] = "Critical"

    inventory_metrics = st.columns(6)
    inventory_metrics[0].metric(
        "SKU–DC positions", format_integer(len(inventory_display))
    )
    inventory_metrics[1].metric(
        "At / below safety",
        format_integer(inventory_display["below_safety_stock"].sum()),
    )
    inventory_metrics[2].metric(
        "Fully committed stock",
        format_integer(inventory_display["free_stock"].le(0).sum()),
    )
    inventory_metrics[3].metric(
        "Contested positions",
        format_integer(inventory_display["contested"].sum()),
    )
    inventory_metrics[4].metric(
        "Allocation gap",
        f"{inventory_display['allocation_gap'].sum():,.0f}",
    )
    inventory_metrics[5].metric(
        "Inventory-linked value at risk",
        format_compact_currency(inventory_display["value_at_risk"].sum()),
    )

    dc_inventory = (
        inventory_display.groupby(["dc_id", "dc_name"], as_index=False)
        .agg(
            positions=("sku_id", "nunique"),
            safety_breaches=("below_safety_stock", "sum"),
            critical_positions=(
                "pressure_status",
                lambda values: values.eq("Critical").sum(),
            ),
            stock_on_hand=("stock_on_hand_quantity", "sum"),
            reserved_stock=("reserved_quantity", "sum"),
            free_stock=("free_stock", "sum"),
            open_demand=("open_demand", "sum"),
            allocation_gap=("allocation_gap", "sum"),
            value_at_risk=("value_at_risk", "sum"),
        )
    )
    dc_inventory["safety_breach_share"] = (
        dc_inventory["safety_breaches"] / dc_inventory["positions"]
    )
    dc_inventory["reserved_share"] = (
        dc_inventory["reserved_stock"]
        / dc_inventory["stock_on_hand"].replace(0, pd.NA)
    )
    network_chart, network_table = st.columns([2, 3])
    with network_chart:
        st.markdown("**Safety-stock pressure by DC**")
        st.bar_chart(
            dc_inventory.set_index("dc_id")[
                ["safety_breaches", "critical_positions"]
            ]
        )
    with network_table:
        st.markdown("**DC inventory network summary**")
        st.dataframe(
            dc_inventory,
            hide_index=True,
            width="stretch",
            column_config={
                "safety_breach_share": st.column_config.NumberColumn(
                    "Safety breach share", format="percent"
                ),
                "reserved_share": st.column_config.NumberColumn(
                    "Reserved share", format="percent"
                ),
                "value_at_risk": st.column_config.NumberColumn(
                    "Value at risk", format="$%.0f"
                ),
            },
        )

    st.markdown("**Prioritized SKU–DC positions**")
    pressure_rank = {"Critical": 0, "High": 1, "Medium": 2, "Healthy": 3}
    inventory_display = (
        inventory_display.assign(
            pressure_rank=inventory_display["pressure_status"].map(
                pressure_rank
            )
        )
        .sort_values(
            ["pressure_rank", "value_at_risk", "allocation_gap"],
            ascending=[True, False, False],
        )
        .drop(columns="pressure_rank")
    )
    st.dataframe(
        inventory_display[
            [
                "pressure_status",
                "dc_id",
                "dc_name",
                "sku_id",
                "sku_name",
                "category",
                "stock_on_hand_quantity",
                "reserved_quantity",
                "free_stock",
                "safety_stock_quantity",
                "reserved_stock_ratio",
                "free_stock_coverage",
                "open_lines",
                "open_demand",
                "allocation_gap",
                "expected_risky_quantity",
                "value_at_risk",
                "contested",
            ]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "pressure_status": "Pressure",
            "reserved_stock_ratio": st.column_config.NumberColumn(
                "Reserved", format="percent"
            ),
            "free_stock_coverage": st.column_config.NumberColumn(
                "Demand coverage", format="percent"
            ),
            "value_at_risk": st.column_config.NumberColumn(
                "Value at risk", format="$%.0f"
            ),
        },
    )
    st.caption(
        "Current inventory is a live decision overlay only; it is not inserted "
        "into historical XGBoost training."
    )

with rca_tab:
    failed_rca = delivered_rca[~delivered_rca["otif_success"]].copy()
    unresolved_count = int(failed_rca["rca_unresolved"].sum())
    multi_cause_count = int((failed_rca["cause_count"] > 1).sum())

    st.subheader("Closed-order root cause analysis")
    rca_metrics = st.columns(4)
    rca_metrics[0].metric("OTIF failures", format_integer(len(failed_rca)))
    rca_metrics[1].metric(
        "Failures with identified cause",
        f"{1 - unresolved_count / len(failed_rca):.1%}" if len(failed_rca) else "0.0%",
    )
    rca_metrics[2].metric("Multi-cause failures", format_integer(multi_cause_count))
    rca_metrics[3].metric("Unresolved failures", format_integer(unresolved_count))

    cause_counts = (
        failed_rca[list(RCA_CAUSES)]
        .sum()
        .rename(index=RCA_CAUSES)
        .sort_values(ascending=True)
        .rename("Affected orders")
    )
    st.caption(
        "Each deterministic RCA rule runs independently, so one failed order can "
        "appear under multiple contributing causes."
    )
    st.bar_chart(cause_counts, horizontal=True)
    rca_trend = delivered_rca.copy()
    rca_trend["Month"] = (
        rca_trend["actual_delivery_datetime"].dt.to_period("M").astype(str)
    )
    monthly_rca = (
        rca_trend.groupby("Month", as_index=False)
        .agg(
            delivered_orders=("order_id", "nunique"),
            failed_orders=("otif_success", lambda values: (~values).sum()),
            unresolved_orders=("rca_unresolved", "sum"),
            multi_cause_orders=("cause_count", lambda values: values.gt(1).sum()),
        )
    )
    monthly_rca["failure_rate"] = (
        monthly_rca["failed_orders"] / monthly_rca["delivered_orders"]
    )
    monthly_rca["unresolved_rate"] = (
        monthly_rca["unresolved_orders"]
        / monthly_rca["failed_orders"].replace(0, pd.NA)
    )
    trend_chart, origin_chart = st.columns(2)
    with trend_chart:
        st.markdown("**RCA trend over time**")
        st.line_chart(
            monthly_rca.set_index("Month")[
                ["failure_rate", "unresolved_rate"]
            ]
        )
    with origin_chart:
        st.markdown("**Originating pathways**")
        originating_counts = (
            failed_rca["primary_category"].value_counts().sort_values()
        )
        st.bar_chart(originating_counts, horizontal=True)
    recurring_frames = []
    for entity_type, column in [
        ("SKU", "sku_id"),
        ("DC", "dc_id"),
        ("Carrier", "carrier_id"),
    ]:
        recurring = (
            failed_rca.groupby(column, as_index=False)
            .agg(
                failed_orders=("order_id", "nunique"),
                cause_occurrences=("cause_count", "sum"),
                unresolved=("rca_unresolved", "sum"),
            )
            .nlargest(5, "failed_orders")
            .rename(columns={column: "Entity"})
        )
        recurring.insert(0, "Entity type", entity_type)
        recurring_frames.append(recurring)
    st.markdown("**Recurring failure hotspots**")
    st.dataframe(
        pd.concat(recurring_frames, ignore_index=True),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Cause bars show occurrences, not mutually exclusive failed orders. "
        "One failed order may contribute to multiple causes."
    )

    st.divider()
    st.subheader("Explain a delivered order")
    selectable_orders = failed_rca.sort_values(
        ["cause_count", "order_value"], ascending=[False, False]
    )["order_id"].tolist()
    scenario_historical_order = (
        selected_scenario["order_id"]
        if selected_scenario["tab"] == "Historical RCA Explorer"
        else None
    )
    selected_order_id = st.selectbox(
        "Order ID",
        selectable_orders,
        index=(
            selectable_orders.index(scenario_historical_order)
            if scenario_historical_order in selectable_orders
            else 0
        ),
        help="Search or select any delivered order that missed OTIF.",
    )
    selected = failed_rca[failed_rca["order_id"] == selected_order_id].iloc[0]
    selected_causes = [
        display_name
        for column, display_name in RCA_CAUSES.items()
        if selected[column] == 1
    ]

    time_delta_hours = (
        selected["actual_delivery_datetime"] - selected["promised_window_end"]
    ).total_seconds() / 3600
    quantity_shortfall = int(
        selected["ordered_quantity"] - selected["delivered_quantity"]
    )

    order_columns = st.columns(5)
    order_columns[0].metric("Order", selected["order_id"])
    order_columns[1].metric(
        "Time outcome", f"{time_delta_hours:.1f}h late" if time_delta_hours > 0 else "On time"
    )
    order_columns[2].metric(
        "Quantity outcome",
        f"{quantity_shortfall} units short" if quantity_shortfall > 0 else "In full",
    )
    order_columns[3].metric("Order value", format_currency(selected["order_value"]))
    order_columns[4].metric("Contributing causes", format_integer(len(selected_causes)))
    owner_by_category = {
        "Vendor / Procurement": "Procurement",
        "Inventory Availability": "Inventory Planning",
        "DC / Warehouse": "DC / Warehouse Operations",
        "Transportation / Carrier": "Transportation",
        "Customer Delivery": "Customer Service",
        "Unresolved": "Model Governance",
    }
    selected_owner = owner_by_category.get(
        selected["primary_category"],
        "Model Governance",
    )
    selected_recurrence = int(
        failed_rca["sku_id"].eq(selected["sku_id"]).sum()
    )
    rca_context = st.columns(4)
    rca_context[0].metric("RCA status", "Unresolved" if selected["rca_unresolved"] else "Resolved")
    rca_context[1].metric("Responsible owner", selected_owner)
    rca_context[2].metric(
        "SKU failure recurrence", format_integer(selected_recurrence)
    )
    rca_context[3].metric("Corrective action taken", "Not available")

    st.markdown(
        f"**Primary cause:** {selected['primary_category']} — "
        f"{selected['primary_cause']}"
    )
    if selected_causes:
        st.markdown("**Rule-derived contributing causes**")
        st.write(" · ".join(selected_causes))
    else:
        st.warning(
            "No detailed cause was resolved by the deterministic rules."
        )

    narrative_outcomes = []
    if time_delta_hours > 0:
        narrative_outcomes.append(f"arrived {time_delta_hours:.1f} hours late")
    if quantity_shortfall > 0:
        narrative_outcomes.append(f"was {quantity_shortfall} units short")
    cause_text = (
        ", ".join(selected_causes)
        if selected_causes
        else "no detailed cause could be resolved"
    )
    st.info(
        f"Order {selected['order_id']} {' and '.join(narrative_outcomes)}. "
        f"The deterministic RCA engine identifies {cause_text}.",
        icon="🔎",
    )

    historical_trajectory = risk_models["historical_trajectories"]
    historical_trajectory = historical_trajectory[
        historical_trajectory["order_line_id"].eq(
            selected["order_line_id"]
        )
    ].sort_values("as_of_datetime")
    st.markdown("**Point-in-time risk trajectory**")
    if historical_trajectory.empty:
        st.info("No historical point-in-time snapshots are available for this line.")
    else:
        st.line_chart(
            historical_trajectory.set_index("as_of_datetime")[
                [
                    "time_probability",
                    "full_probability",
                    "overall_probability",
                ]
            ]
        )
        first_alert = historical_trajectory[
            historical_trajectory["overall_probability"].ge(
                risk_models["thresholds"]["overall_failure"]
            )
        ].head(1)
        if not first_alert.empty:
            first_alert_timestamp = first_alert.iloc[0]["as_of_datetime"]
            detection_lead_hours = (
                selected["promised_window_end"] - first_alert_timestamp
            ).total_seconds() / 3600
            trajectory_metrics = st.columns(3)
            trajectory_metrics[0].metric(
                "First threshold crossing",
                f"{first_alert_timestamp:%d %b %Y, %H:%M}",
            )
            trajectory_metrics[1].metric(
                "Detection lead time",
                f"{detection_lead_hours / 24:.1f} days",
            )
            trajectory_metrics[2].metric(
                "Historical snapshots",
                format_integer(len(historical_trajectory)),
            )
        st.dataframe(
            historical_trajectory[
                [
                    "snapshot_stage",
                    "as_of_datetime",
                    "time_probability",
                    "full_probability",
                    "overall_probability",
                ]
            ],
            hide_index=True,
            width="stretch",
            column_config={
                "as_of_datetime": st.column_config.DatetimeColumn(
                    "Snapshot", format="DD MMM YYYY, HH:mm"
                ),
                "time_probability": st.column_config.NumberColumn(
                    "Time risk", format="percent"
                ),
                "full_probability": st.column_config.NumberColumn(
                    "Full risk", format="percent"
                ),
                "overall_probability": st.column_config.NumberColumn(
                    "Overall risk", format="percent"
                ),
            },
        )
        st.caption(
            "Trajectory uses genuine historical as-of snapshots rescored by the "
            "current calibrated models; it is not fabricated daily run history."
        )

    if pd.notna(selected["matched_po_id"]):
        st.caption(
            f"Vendor attribution uses highest timing relevance: "
            f"{selected['matched_po_id']}."
        )

    st.markdown("**Observable order evidence**")
    evidence = pd.DataFrame(
        {
            "Evidence": [
                "Promise deadline",
                "Actual delivery",
                "Ordered → allocated",
                "Allocated → shipped",
                "Shipped → delivered",
                "Ready → actual ship",
                "Delivery exception",
                "Distribution center",
                "Carrier",
            ],
            "Observed value": [
                selected["promised_window_end"].strftime("%d %b %Y, %H:%M"),
                selected["actual_delivery_datetime"].strftime("%d %b %Y, %H:%M"),
                f"{selected['ordered_quantity']:.0f} → {selected['allocated_quantity']:.0f}",
                f"{selected['allocated_quantity']:.0f} → {selected['shipped_quantity']:.0f}",
                f"{selected['shipped_quantity']:.0f} → {selected['delivered_quantity']:.0f}",
                (
                    f"{selected['ready_to_ship_datetime']:%d %b, %H:%M} → "
                    f"{selected['actual_ship_datetime']:%d %b, %H:%M}"
                ),
                selected["delivery_exception_code"],
                f"{selected['dc_id']} · {selected['dc_name']}",
                selected["carrier_id"],
            ],
        }
    )
    st.dataframe(evidence, hide_index=True, width="stretch")
    st.caption(
        "Primary cause follows the PDF's upstream operational order. Because no "
        "direct order-to-PO key exists, vendor attribution uses the most recent "
        "eligible SKU–DC PO promised before planned shipment."
    )

with quality_tab:
    st.subheader("Model performance and calibration")
    trust_metrics = st.columns(6)
    trust_metrics[0].metric(
        "Time ROC-AUC",
        f"{risk_models['metrics']['time_failure_roc_auc']:.3f}",
    )
    trust_metrics[1].metric(
        "Time PR-AUC",
        f"{risk_models['metrics']['time_failure_pr_auc']:.3f}",
    )
    trust_metrics[2].metric(
        "Full ROC-AUC",
        f"{risk_models['metrics']['full_failure_roc_auc']:.3f}",
    )
    trust_metrics[3].metric(
        "Full PR-AUC",
        f"{risk_models['metrics']['full_failure_pr_auc']:.3f}",
    )
    trust_metrics[4].metric(
        "Overall Brier",
        f"{risk_models['metrics']['overall_failure_brier']:.3f}",
    )
    trust_metrics[5].metric(
        "Model disagreement",
        f"{risk_models['bayesian_disagreement_rate']:.1%}",
    )
    validation_tab, confusion_tab, bayesian_tab, drift_tab = st.tabs(
        [
            "XGBoost validation",
            "Confusion matrices",
            "Bayesian validation",
            "Feature drift",
        ]
    )
    with validation_tab:
        st.dataframe(
            risk_models["validation"],
            hide_index=True,
            width="stretch",
        )
        st.dataframe(
            risk_models["threshold_capacity"],
            hide_index=True,
            width="stretch",
        )
    with confusion_tab:
        st.dataframe(
            risk_models["confusion_matrices"],
            hide_index=True,
            width="stretch",
            column_config={
                "Threshold": st.column_config.NumberColumn(format="percent"),
                "Positive class share": st.column_config.NumberColumn(
                    format="percent"
                ),
            },
        )
    with bayesian_tab:
        st.dataframe(
            risk_models["bayesian_validation"],
            hide_index=True,
            width="stretch",
        )
        st.dataframe(
            risk_models["bayesian_calibration"],
            hide_index=True,
            width="stretch",
        )
    with drift_tab:
        drift = risk_models["feature_drift"]
        drift_counts = drift["Status"].value_counts()
        drift_metrics = st.columns(3)
        drift_metrics[0].metric(
            "Stable features", format_integer(drift_counts.get("Stable", 0))
        )
        drift_metrics[1].metric(
            "Watch features", format_integer(drift_counts.get("Watch", 0))
        )
        drift_metrics[2].metric(
            "Review features", format_integer(drift_counts.get("Review", 0))
        )
        st.bar_chart(
            drift.head(15).set_index("Feature")["Standardized shift"],
            horizontal=True,
        )
        st.dataframe(
            drift,
            hide_index=True,
            width="stretch",
        )

    st.subheader("Scoring cadence and history")
    latest_run = scoring_runs.iloc[-1]
    history_metrics = st.columns(4)
    history_metrics[0].metric("Model version", latest_run["model_version"])
    history_metrics[1].metric(
        "Last data timestamp", str(latest_run["data_timestamp"])
    )
    history_metrics[2].metric(
        "Target scoring cadence", latest_run["target_scoring_cadence"]
    )
    history_metrics[3].metric(
        "Target retraining cadence",
        latest_run["target_retraining_cadence"],
    )
    st.dataframe(
        scoring_runs,
        hide_index=True,
        width="stretch",
    )
    st.caption(
        f"Prediction history contains {len(prediction_history):,} rows across "
        f"{len(scoring_runs):,} unique scoring runs. Cadence is metadata for the "
        "demo; no production scheduler is configured."
    )
    st.download_button(
        "Download scoring_runs.csv",
        scoring_runs.to_csv(index=False),
        file_name="scoring_runs.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download prediction_history.csv",
        prediction_history.to_csv(index=False),
        file_name="prediction_history.csv",
        mime="text/csv",
    )
    st.divider()
    st.subheader("Data quality and leakage audit")
    persisted_audit = load_persisted_data_audit()
    if "audit_results" not in st.session_state and not persisted_audit.empty:
        st.session_state["audit_results"] = pd.concat(
            [persisted_audit, run_model_audit(risk_models)],
            ignore_index=True,
        )
    if st.button("Run full eight-table audit"):
        st.session_state["audit_results"] = pd.concat(
            [load_data_audit(), run_model_audit(risk_models)],
            ignore_index=True,
        )
    if "audit_results" not in st.session_state:
        st.info(
            "Run the audit to inspect schema, integrity, chronology, quantity, "
            "controlled-vocabulary, class-balance, and leakage checks."
        )
    else:
        audit_results = st.session_state["audit_results"]
        status_counts = audit_results["Status"].value_counts()
        quality_metrics = st.columns(4)
        quality_metrics[0].metric(
            "Passed checks", format_integer(status_counts.get("PASS", 0))
        )
        quality_metrics[1].metric(
            "Warnings", format_integer(status_counts.get("WARNING", 0))
        )
        quality_metrics[2].metric(
            "Failed checks", format_integer(status_counts.get("FAIL", 0))
        )
        quality_metrics[3].metric("Tables audited", "8")
        if status_counts.get("FAIL", 0) == 0:
            st.success(
                "No blocking schema, integrity, chronology, quantity, or leakage "
                "violations were detected."
            )
        else:
            st.error(
                "Blocking data or leakage violations are present. Model outputs "
                "should not be presented as healthy until resolved."
            )
        st.dataframe(
            audit_results.sort_values(
                ["Status", "Area", "Check"],
                key=lambda values: values.map(
                    {"FAIL": 0, "WARNING": 1, "PASS": 2}
                )
                if values.name == "Status"
                else values,
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Warnings are disclosed limitations rather than silent defaults: no "
            "carrier master exists, branch success rates are below the PDF's "
            "80–95% expectation, and vendor RCA lineage is inferred from SKU, DC, "
            "and timing because orders have no direct PO key."
        )
    st.divider()
    st.subheader("Assumptions, limitations and ownership")
    governance = pd.DataFrame(
        [
            {
                "Topic": "Financial assumptions",
                "Current treatment": (
                    f"{CONVERSION_LOSS_RATE:.0%} conversion-loss rate and "
                    f"{PENALTY_RATE:.0%} pilot penalty rate"
                ),
                "Owner": "Business sponsor",
            },
            {
                "Topic": "SKU criticality",
                "Current treatment": "Unavailable; priority-weighted impact omitted",
                "Owner": "Master-data owner",
            },
            {
                "Topic": "Customer contracts",
                "Current treatment": "No customer-specific target or penalty data",
                "Owner": "Customer Service",
            },
            {
                "Topic": "Vendor attribution",
                "Current treatment": "SKU + DC + timing + dependency quantity",
                "Owner": "Procurement",
            },
            {
                "Topic": "Historical inventory",
                "Current treatment": "Current inventory is live overlay only",
                "Owner": "Inventory Planning",
            },
            {
                "Topic": "Order capture",
                "Current treatment": "Declared Phase-two data gap; no causal claim",
                "Owner": "Order Management",
            },
            {
                "Topic": "Scheduling",
                "Current treatment": "Daily/weekly target metadata; no scheduler",
                "Owner": "Model Governance",
            },
            {
                "Topic": "Realized business value",
                "Current treatment": "Blank until executed actions and outcomes exist",
                "Owner": "Pilot owner",
            },
        ]
    )
    st.dataframe(governance, hide_index=True, width="stretch")
