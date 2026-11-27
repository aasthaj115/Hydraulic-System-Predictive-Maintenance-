# Predictive Maintenance of a Hydraulic Test Rig

Machine learning system that detects faults in four hydraulic components (**cooler, valve, pump, accumulator**) from sensor data and converts each prediction into a **Low / Medium / High failure-risk level**. Includes a Streamlit dashboard for live predictions.

**Team:** Aryan Mandloi, Khushi Bastian, Aastha Jain, Aniket Chaudhary

---

## 1. Problem statement
Given historical machine sensor readings (temperature, vibration, pressure, flow, power and operating hours), build a model that predicts potential equipment failures before they occur, so maintenance can be planned instead of reacting to breakdowns.

## 2. Dataset
- **Source:** *Condition Monitoring of Hydraulic Systems* (ZeMA gGmbH, UCI Machine Learning Repository)
- **Size:** 2,205 machine cycles of 60 seconds each, recorded from a hydraulic test rig
- **Raw data:** 17 sensors, 43,680 values per cycle
- **Project CSV** (`data/predictive_maintenance_dataset.csv`): 56 columns. Each sensor is summarised per cycle as mean, std, min and max, giving **45 features**
- **Targets** (1 = degraded, 0 = healthy): `cooler_fault`, `valve_fault`, `pump_fault`, `accumulator_fault`
- **Not available:** rotational speed (motor power is used as the closest signal)

## 3. Preprocessing
1. Converted the raw per-sensor files to CSV and summarised each cycle (mean, std, min, max)
2. Created a binary fault label for each component from its condition value
3. Checked for missing values (none found)
4. Removed leakage columns (`*_condition_pct`, `pump_leakage_level`, `accumulator_pressure_bar`, `num_faulty_components`, `cycle`, `operating_hours`) so the model cannot read the answer directly
5. Stratified 80/20 train/test split with 5-fold cross-validation (`random_state = 42`)

## 4. Models and experiments
| Model | Purpose |
|---|---|
| Logistic Regression | Baseline |
| Decision Tree | Interpretable baseline |
| Random Forest | Main model, tuned with GridSearchCV (scored on recall) |
| Gradient Boosting (and XGBoost if installed) | Advanced comparison |

Every run is logged in `results/experiment_log_<component>.csv`, and the combined table is `results/all_model_results.csv`.

## 5. Results

### Tuned Random Forest (random 80/20 split, 441 test cycles)
| Component | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Cooler | 99.8% | 100% | 99.7% | 0.998 | 1.000 |
| Valve | 99.1% | 98.2% | 100% | 0.991 | 0.998 |
| Pump | 100% | 100% | 100% | 1.000 | 1.000 |
| Accumulator | 99.6% | 99.4% | 100% | 0.997 | 1.000 |

- Tree-based models (Random Forest, Gradient Boosting) were the strongest. Logistic Regression and the single Decision Tree were weaker on valve and accumulator.
- Recall is 100% for valve, pump and accumulator, so no real fault was missed on the test set. Recall matters most because a missed failure costs more than a false alarm.
- Most useful signals: efficiency factor, cooling efficiency, flow and pressure measurements.

### Failure-risk levels
The predicted fault probability becomes a risk level: **Low** (< 0.3), **Medium** (0.3 to 0.7), **High** (> 0.7). Most cycles fall clearly into Low or High, giving maintenance teams a simple priority list.

### Harder test: train on the first 80% of cycles, test on the last 20%
| Component | Accuracy | Note |
|---|---|---|
| Cooler | 100% | The last 20% of cycles contain no faulty cooler cycles, so recall cannot be measured |
| Valve | about 80% | Moderate drop |
| Pump | 100% | No drop |
| Accumulator | about 18% | Severe drop: the model does not generalise to later cycles |

The random-split scores above are therefore optimistic and should not be read as real-world performance.

## 6. Dashboard
A Streamlit app (`app.py`) with four tabs:
- **Live prediction:** pick a cycle or adjust key sensor sliders and see the risk for all four components
- **Batch upload:** upload a CSV and get a risk level for every row, with a download button
- **Model insights:** results table and feature importance per component
- **About & limits**

![Dashboard]("C:\Users\DELL\OneDrive\Pictures\Screenshots\Screenshot 2026-11-25 192243.png")
![Fault prediction]("C:\Users\DELL\OneDrive\Pictures\Screenshots\Screenshot 2026-11-25 193604.png")

## 7. Project structure
```
Predictive-Maintenance-Hydraulic-Rig/
├── app.py                                   # Streamlit dashboard
├── requirements.txt
├── Predictive_Maintenance_Hydraulic_Rig_completed.ipynb   # full notebook
├── data/
│   └── predictive_maintenance_dataset.csv
├── models/
│   ├── all_fault_models.pkl                 # the four tuned models
│   ├── feature_columns.pkl                  # 45 feature names in training order
│   ├── risk_thresholds.pkl
│   └── target_names.pkl
├── results/                                 # experiment logs and result tables
└── screenshots/                             # EDA, training and dashboard images
```

## 8. How to run

**Notebook (Google Colab)**
1. Upload the notebook to Colab and put `predictive_maintenance_dataset.csv` in your Google Drive (update `CSV_PATH` if needed)
2. Click *Runtime → Run all* (the all-components section takes about 1 to 3 minutes)

**Dashboard (local)**
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (use: source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
streamlit run app.py
```
Then open http://localhost:8501. Use the same scikit-learn version as Colab to avoid warnings when loading the `.pkl` files.

## 9. Limitations
1. All data comes from one laboratory test rig, so results may not transfer to real machines.
2. Random-split scores are optimistic because neighbouring cycles are nearly identical.
3. The model generalises poorly to later data, especially for the accumulator.
4. It detects the current fault state and does not forecast time to failure.
5. No rotational-speed sensor exists in the dataset, and the faults were created artificially.
6. Summarising each cycle as mean, std, min and max loses fine-grained detail.

## 10. Future work
- Time-series features or deep learning on the raw 100 Hz signals
- Predicting remaining useful life instead of only the current state
- Testing on data from other machines to check generalisation

## 11. Team contributions
| Member | Contribution |
|---|---|
| Aryan Mandloi | Dataset collection, data preprocessing, EDA and PPT preparation |
| Khushi Bastian | Project research, documentation, Feature engineering, model development and  training |
| Aastha Jain | Project research, documentation, Python-based implementation, ML development, dashboard integration and testing. |
| Aniket Chaudhary | Model evaluation, performance analysis, visualizations and PPT preparation |

## 12. Tools
Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit, joblib, Google Colab, GitHub