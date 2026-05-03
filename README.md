# Supply Chain Late Delivery Prediction

Predict whether a shipment will be late (`Late_delivery_risk`) **at the moment the order is placed**, using the [DataCo Supply Chain dataset](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis) from Kaggle (180,519 orders, 53 columns).

---

## Project Structure

```
04_supply_chain_late_delivery_prediction/
├── README.md
├── notebook/
│   └── supply_chain_late_delivery_prediction.ipynb   ← main notebook
└── data/
    ├── load_retail_data.py
    ├── raw_data/
    │   └── DataCoSupplyChainDataset.csv
    └── processed/                                     ← auto-created on run
        ├── eda_overview.png
        ├── eda_correlation_heatmap.png
        ├── feature_importance_logistic_regression.png
        ├── feature_importance_random_forest.png
        ├── feature_importance_xgboost.png
        ├── roc_curves_comparison.png
        ├── confusion_matrix_final_threshold_0.4.png
        └── xgboost_late_delivery_model.pkl
```

---

## What the Notebook Covers

| Section | What happens |
|---------|-------------|
| 1. Feature Selection | Filter 53 raw columns to 9 leak-free features; sort chronologically |
| 2. EDA | Class balance, shipment-day distribution, market delay rates, correlation heatmap |
| 3. Baseline Modelling | Logistic Regression, Random Forest, XGBoost on raw features (80/20 time split) |
| 4. Phase 2 Strategy | Diagnose why baseline stalls at 69% accuracy |
| 5. Feature Engineering | Add `Order_Week`, `Order_DayOfWeek`, `Region_Lag_5`, `Market_Lag_10` |
| 6. Phase 2 Results | Engineered models — accuracy ~75%, recall (Late) ~76%, AUC ~0.82 |
| 7. ROC Curves | Side-by-side ROC curves for all three engineered models |
| 8. Threshold Tuning | Lower XGBoost threshold to 0.40 → recall climbs to **81%** |
| 9. Conclusion | Summary + all outputs saved to `data/processed/` |

---

## Key Results

| Model | Accuracy | ROC AUC | Recall (Late) |
|-------|----------|---------|---------------|
| Logistic Regression (baseline) | 0.69 | 0.71 | 0.59 |
| Random Forest (baseline) | 0.69 | 0.74 | 0.58 |
| XGBoost (baseline) | 0.69 | 0.74 | 0.54 |
| **XGBoost (engineered, threshold 0.4)** | **0.75** | **0.82** | **0.81** |

The biggest performance driver was **lag features** — the rolling late-delivery rate in the same Region and Market acts as a real-time stress sensor for active disruptions (port strikes, weather events).

---

## How to Run

```bash
# 1. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn xgboost joblib

# 2. Open the notebook
jupyter notebook notebook/supply_chain_late_delivery_prediction.ipynb

# 3. Run All Cells (Kernel → Restart & Run All)
#    Outputs are saved automatically to data/processed/
```

---

## Key Design Decisions

- **Chronological split** (not random) — prevents future data leaking into training, which is critical for time-series data.
- **`.shift(1)` in lag features** — the rolling window only looks at orders placed *before* the current one, ensuring zero leakage.
- **Threshold tuning separate from model training** — the 0.4 threshold is a business decision, not a model hyperparameter. Missing a late delivery costs far more than investigating a false alarm.
