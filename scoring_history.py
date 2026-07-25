from __future__ import annotations

from pathlib import Path

import pandas as pd


SCORING_CADENCE = "Daily"
RETRAINING_CADENCE = "Weekly"


def _run_id(model_version: str, scoring_datetime: pd.Timestamp) -> str:
    timestamp = pd.Timestamp(scoring_datetime).strftime("%Y%m%dT%H%M%S")
    return f"{model_version}-{timestamp}"


def record_scoring_run(
    predictions: pd.DataFrame,
    entity_scores: pd.DataFrame,
    model_bundle: dict,
    output_dir: Path,
    conversion_loss_rate: float,
    penalty_rate: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_dir.mkdir(exist_ok=True)
    scoring_datetime = pd.Timestamp(predictions["snapshot_datetime"].iloc[0])
    run_id = _run_id(model_bundle["model_version"], scoring_datetime)
    generated_at = pd.Timestamp.now(tz="UTC")
    manifest_path = output_dir / "scoring_runs.csv"
    history_path = output_dir / "prediction_history.csv"

    if manifest_path.exists():
        manifest = pd.read_csv(manifest_path)
    else:
        manifest = pd.DataFrame()
    existing_runs = set(manifest.get("run_id", pd.Series(dtype=str)))
    if run_id not in existing_runs:
        run = pd.DataFrame(
            [
                {
                    "run_id": run_id,
                    "generated_at": generated_at,
                    "data_timestamp": scoring_datetime,
                    "model_version": model_bundle["model_version"],
                    "model_fit_timestamp": model_bundle["model_fit_timestamp"],
                    "target_scoring_cadence": SCORING_CADENCE,
                    "target_retraining_cadence": RETRAINING_CADENCE,
                    "next_target_score": scoring_datetime
                    + pd.Timedelta(days=1),
                    "next_target_retrain": model_bundle[
                        "model_fit_timestamp"
                    ]
                    + pd.Timedelta(days=7),
                    "training_snapshots": model_bundle[
                        "training_snapshots"
                    ],
                    "calibration_snapshots": model_bundle[
                        "calibration_snapshots"
                    ],
                    "test_snapshots": model_bundle["test_snapshots"],
                    "source_feature_count": model_bundle[
                        "model_feature_count"
                    ],
                    "time_alert_threshold": model_bundle["thresholds"][
                        "time_failure"
                    ],
                    "full_alert_threshold": model_bundle["thresholds"][
                        "full_failure"
                    ],
                    "overall_alert_threshold": model_bundle["thresholds"][
                        "overall_failure"
                    ],
                    "time_test_recall": model_bundle["metrics"][
                        "time_failure_recall"
                    ],
                    "full_test_recall": model_bundle["metrics"][
                        "full_failure_recall"
                    ],
                    "overall_test_recall": model_bundle["metrics"][
                        "overall_failure_recall"
                    ],
                    "prediction_rows": len(predictions),
                    "entity_rows": len(entity_scores),
                    "portfolio_value_at_risk": (
                        predictions["current_otif_exposure"]
                        * model_bundle["sources"]["orders"]
                        .set_index("order_line_id")
                        .loc[predictions["order_line_id"], "order_value"]
                        .to_numpy()
                    ).sum(),
                    "conversion_loss_rate_assumption": conversion_loss_rate,
                    "penalty_rate_assumption": penalty_rate,
                    "scheduler_status": "Metadata only — no scheduler configured",
                }
            ]
        )
        manifest = pd.concat([manifest, run], ignore_index=True)
        manifest.to_csv(manifest_path, index=False)

        history_rows = predictions.copy()
        history_rows.insert(0, "run_id", run_id)
        history_rows.insert(1, "generated_at", generated_at)
        if history_path.exists():
            history = pd.read_csv(history_path)
            history = pd.concat([history, history_rows], ignore_index=True)
        else:
            history = history_rows
        history.to_csv(history_path, index=False)
    elif history_path.exists():
        history = pd.read_csv(history_path)
    else:
        history = pd.DataFrame()
    return manifest, history
