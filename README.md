# OTIF Performance Intelligence Demo

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m streamlit run app.py
```

Open `http://localhost:8501` if the browser does not open automatically. The
first start trains the demo models and can take a few minutes; generated
predictions and audit history are written under `outputs/`.

The demo currently provides:

- an executive operational overview from the supplied Excel workbooks;
- an active-order watchlist and inventory-pressure view;
- deterministic closed-order RCA with primary and contributing causes;
- separate late-delivery and in-full risk models for active orders.
- TreeSHAP risk drivers, deterministic mitigations, and contested-resource alerts.
- leakage-safe as-of order/lifecycle features without raw entity IDs.
- the complete 47-feature point-in-time operational model matrix.
- calibrated branch and overall OTIF probabilities with recall-tuned thresholds;
- probability-weighted portfolio value at risk and stage-wise validation metrics.
- a five-pathway Bayesian mechanism view with exact inference and confidence.
- chronological Bayesian cause/outcome validation and calibration diagnostics.
- SKU, vendor, DC, carrier-lane, and customer hotspot/impact rollups.
- exact 32-scenario pathway Shapley attribution with reconciled baseline risk.
- eight-table data-quality, integrity, and point-in-time leakage auditing.
- hierarchical probabilities and statuses for all 13 operational sub-causes.
- persisted `open_order_predictions` and `entity_risk_scores` output tables.
- fixed five-part order impact and recommended-action narrative.
- idempotent scoring-run metadata and append-only prediction history.
- data-driven walkthrough shortcuts for key demo scenarios.
- executive OTIF command centre and Prevent/Recover/Monitor operational queue.
- integrated Order 360 chronology, evidence, trust, protective SHAP and reconciliation.
- visual network hotspots, exposure-intensity matrix, and inventory pressure analysis.
- structured what-if actions and append-only human decision ledger.
- historical risk trajectories, RCA trends, confusion matrices and drift governance.
- final seven-section command-centre application architecture.
- Kearney purple, white, black and grey visual theme.
- final four-page manager dashboard matching the approved structural layout.
- screenshot-safe wrapping cards, full-label SHAP rows and coloured risk attribution.

The demo is designed for local presentation and human-in-the-loop decision support.
