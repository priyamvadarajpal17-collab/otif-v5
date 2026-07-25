from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PATHWAY_KEYS = {
    "Vendor / Procurement": "vendor",
    "Inventory Availability": "inventory",
    "DC / Warehouse": "dc",
    "Transportation / Carrier": "transport",
    "Customer Delivery": "customer",
}
DECISION_COLUMNS = [
    "decision_id",
    "alert_id",
    "order_id",
    "order_line_id",
    "first_alert_timestamp",
    "recommended_action",
    "proposed_owner",
    "planner_decision",
    "decision_timestamp",
    "decision_deadline",
    "override_reason",
    "executed_action",
    "execution_status",
    "execution_timestamp",
    "final_otif_outcome",
    "impact_realized",
    "model_version",
]


def action_pathway(order: pd.Series) -> str:
    if order["resource_contested"]:
        return "inventory"
    return PATHWAY_KEYS.get(order["dominant_attributed_pathway"], "dc")


def build_action_package(
    order: pd.Series,
    post_action_risk: float | None,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    pathway = action_pathway(order)
    quantity_gap = max(float(order["quantity_gap"]), 0)
    configurations = {
        "vendor": {
            "action": "Expedite the relevant vendor PO and confirm revised receipt",
            "owner": "Procurement",
            "resource": f"Inbound supply for {order['sku_id']}",
            "alternative": "Reallocate inventory from an alternate DC",
        },
        "inventory": {
            "action": (
                f"Reallocate {quantity_gap:.0f} units of {order['sku_id']} "
                f"to {order['order_id']}"
                if quantity_gap > 0
                else f"Reserve available {order['sku_id']} inventory for the order"
            ),
            "owner": "Inventory Planner",
            "resource": f"{max(quantity_gap, 1):.0f} units of {order['sku_id']}",
            "alternative": "Expedite the relevant vendor PO",
        },
        "dc": {
            "action": "Prioritize the order in the next warehouse processing wave",
            "owner": "DC / Warehouse Operations",
            "resource": f"Priority processing capacity at {order['dc_id']}",
            "alternative": "Shift fulfilment to an alternate DC",
        },
        "transport": {
            "action": "Intervene with the carrier and secure a protected delivery ETA",
            "owner": "Transportation",
            "resource": f"Carrier capacity on {order['lane']}",
            "alternative": "Change carrier or route",
        },
        "customer": {
            "action": "Confirm the customer receiving appointment and access window",
            "owner": "Customer Service",
            "resource": f"Confirmed receiving slot for {order['customer_id']}",
            "alternative": "Escalate to the customer service owner",
        },
    }
    config = configurations[pathway]
    if order["resource_contested"]:
        feasibility = "Contested"
    elif pathway == "inventory":
        feasibility = (
            "Feasible"
            if pd.notna(order["free_stock"])
            and order["free_stock"] >= quantity_gap
            else "Not feasible"
        )
    elif pathway == "dc":
        feasibility = (
            "Feasible"
            if order["scheduled_workload_ratio_ship_day"] <= 1
            else "Contested"
        )
    else:
        feasibility = "Feasibility not assessed"

    hours = float(order["hours_to_promise"])
    if hours <= 0:
        deadline_hours = 2
    elif hours < 6:
        deadline_hours = 1
    elif hours < 24:
        deadline_hours = 4
    else:
        deadline_hours = 24
    priority = (
        "Critical"
        if hours < 6 or feasibility == "Contested"
        else ("High" if order["model_overall_probability"] >= 0.70 else "Medium")
    )

    current_risk = float(order["model_overall_probability"])
    if order["current_time_failure_confirmed"] or post_action_risk is None:
        post_action = np.nan
        risk_reduction = np.nan
        value_protected = np.nan
    else:
        post_action = min(max(float(post_action_risk), 0), 1)
        risk_reduction = max(current_risk - post_action, 0)
        value_protected = risk_reduction * float(order["order_value"])
    return pd.DataFrame(
        [
            {
                "Recommended action": config["action"],
                "Action owner": config["owner"],
                "Priority": priority,
                "Decision deadline": as_of + pd.Timedelta(hours=deadline_hours),
                "Reason": (
                    f"{order['top_probable_sub_root_cause']} · "
                    f"{order['dominant_attributed_pathway']}"
                ),
                "Required resource": config["resource"],
                "Feasibility": feasibility,
                "Competing orders": int(
                    order["competing_orders"]
                    if pd.notna(order["competing_orders"])
                    else 0
                ),
                "Current model risk": current_risk,
                "Expected post-action risk": post_action,
                "Expected risk reduction": risk_reduction,
                "Expected value protected": value_protected,
                "Alternative action": config["alternative"],
                "Escalation rule": (
                    f"Escalate to {config['owner']} if not decided within "
                    f"{deadline_hours} hours"
                ),
                "Estimate label": (
                    "Model-based what-if estimate, not guaranteed causal impact"
                    if pd.notna(post_action)
                    else "Not estimated after a confirmed service failure"
                ),
                "Pathway changed": pathway,
            }
        ]
    )


def load_decision_ledger(output_dir: Path) -> pd.DataFrame:
    path = output_dir / "decision_ledger.csv"
    if not path.exists():
        return pd.DataFrame(columns=DECISION_COLUMNS)
    ledger = pd.read_csv(path)
    for column in DECISION_COLUMNS:
        if column not in ledger:
            ledger[column] = pd.NA
    return ledger[DECISION_COLUMNS]


def record_decision(
    output_dir: Path,
    order: pd.Series,
    action: pd.Series,
    decision: str,
    assigned_owner: str,
    deadline: pd.Timestamp,
    modified_action: str,
    override_reason: str,
    execution_status: str = "Not executed",
    final_otif_outcome: str = "",
    realized_impact: float | None = None,
) -> pd.DataFrame:
    output_dir.mkdir(exist_ok=True)
    ledger = load_decision_ledger(output_dir)
    timestamp = pd.Timestamp.now(tz="UTC")
    decision_id = (
        f"{order['order_line_id']}-{timestamp.strftime('%Y%m%dT%H%M%S%f')}"
    )
    alert_id = (
        f"{order['model_version']}-{order['order_line_id']}-"
        f"{pd.Timestamp(order['scoring_datetime']).strftime('%Y%m%dT%H%M%S')}"
    )
    chosen_action = (
        modified_action.strip()
        if decision == "Modified" and modified_action.strip()
        else action["Recommended action"]
    )
    executed_action = (
        chosen_action
        if execution_status == "Executed"
        else ""
    )
    row = pd.DataFrame(
        [
            {
                "decision_id": decision_id,
                "alert_id": alert_id,
                "order_id": order["order_id"],
                "order_line_id": order["order_line_id"],
                "first_alert_timestamp": order["scoring_datetime"],
                "recommended_action": action["Recommended action"],
                "proposed_owner": assigned_owner,
                "planner_decision": decision,
                "decision_timestamp": timestamp,
                "decision_deadline": deadline,
                "override_reason": override_reason,
                "executed_action": executed_action,
                "execution_status": execution_status,
                "execution_timestamp": (
                    timestamp
                    if execution_status == "Executed"
                    else pd.NaT
                ),
                "final_otif_outcome": final_otif_outcome,
                "impact_realized": (
                    realized_impact
                    if realized_impact is not None
                    else np.nan
                ),
                "model_version": order["model_version"],
            }
        ]
    )
    if ledger.empty:
        ledger = row
    else:
        ledger.loc[len(ledger)] = row.iloc[0]
    ledger.to_csv(output_dir / "decision_ledger.csv", index=False)
    return ledger
