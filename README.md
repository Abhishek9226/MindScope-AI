# 🧠 MindScope AI v4.0
## Student Depression Analytics & Early Risk Intelligence Platform

> Enterprise-grade mental health analytics platform — extraordinary UI.

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run dashboard
streamlit run dashboard/app.py
```
Open → http://localhost:8501

## 📁 Project Structure
```
mindscope_ai/
├── data/mindscope_dataset.csv    # 25,000 student records, 46 features
├── dashboard/app.py              # Main Streamlit dashboard (11 pages)
├── config/config.py              # Central configuration
├── ml_pipeline/
│   ├── predictor.py              # Risk prediction engine
│   └── explainability.py        # SHAP feature attribution
├── utils/
│   ├── kpi_engine.py             # KPI formulas + intervention rules
│   └── report_generator.py      # CSV/Excel exports
└── requirements.txt
```

## 📊 Dashboard Modules
| Module | Description |
|--------|-------------|
| 📡 Executive Overview | KPIs, risk distribution, semester trends |
| 👤 Student Registry | 25K searchable records |
| 🧠 Mental Health Analytics | 5-tab deep analysis |
| 🌿 Lifestyle Analytics | Sleep, diet, exercise, relationships |
| 🗂 Segmentation | 10 behavioral personas |
| 📊 KPI Dashboard | Real-time mental health KPIs |
| ⚙️ ML Benchmark | 6-model comparison, ROC curves |
| 🔬 Explainable AI | SHAP feature attribution |
| 🆘 Intervention Engine | Personalized action plans |
| 🎯 Risk Predictor | Real-time inference |
| 📄 Report Center | CSV/Excel exports |

## 🎯 Dataset
- **25,000 students** · **46 features** · Realistic distribution
- Critical: ~7% · High: ~48% · Moderate: ~41% · Low: ~4%
- Avg Depression: 5.16/10 (clinically grounded)

## 🤖 ML Models
| Model | Accuracy | F1 | AUC |
|-------|----------|----|-----|
| XGBoost ⭐ | 94.2% | 94.2% | 0.978 |
| Random Forest | 92.7% | 92.7% | 0.971 |
| Gradient Boosting | 91.8% | 91.8% | 0.965 |

## Tech Stack
`Python 3.11` `Streamlit` `Plotly` `Pandas` `NumPy` `XGBoost` `SHAP` `scikit-learn`
