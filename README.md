
# AUTOPART INTELLIGENCE

## AI-Enabled Production Disruption Early Warning System

### TCS Hackathon | Manufacturing Domain

## 1. Project Overview

AutoPart Intelligence is an AI-powered decision-support
system designed for automotive spare parts manufacturing
industries.

The system identifies operational warning signals,
assesses disruption risks, estimates business impact
and recommends preventive actions.

## 2. Problem Statement

Manufacturing industries face unexpected production
disruptions due to:

- Machine breakdowns
- Raw material shortages
- Workforce shortages
- Quality defects
- Tool wear
- Maintenance delays
- Production delays

Traditional monitoring systems often identify these
issues after production has already been affected.

## 3. Proposed Solution

Our application integrates machine learning,
risk assessment, business impact analysis and
interactive manufacturing dashboards.

## 4. Key Features

- Machine failure prediction
- Production disruption classification
- Risk prioritization
- Possible contributing factor identification
- Preventive action recommendations
- Financial impact estimation
- Inventory monitoring
- Quality monitoring
- Workforce management
- Interactive simulation
- CSV dataset upload
- Alert escalation workflow
- Downloadable reports

## 5. Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Random Forest
- Plotly
- Joblib
- Ucimlrepo

## 6. Datasets

### AI4I 2020 Predictive Maintenance Dataset

- Source: UCI Machine Learning Repository
- Records: 10,000
- License: CC BY 4.0
- Type: Synthetic industrial benchmark

Official source:
https://archive.ics.uci.edu/dataset/601/ai4i

Features include:

- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear
- Product type

### Automotive Operations Dataset

A separately generated synthetic dataset containing
3,000 automotive manufacturing records.

Data categories:

- Production logs
- Maintenance records
- Shift schedules
- Machine status
- Quality inspection
- Material availability

Synthetic disruption labels are generated using
documented operational thresholds.

## 7. Machine Learning Models

Two Random Forest classifiers are trained independently.

### Model 1: Machine Failure Prediction

Trained using the official AI4I dataset.

### Model 2: Production Disruption Classification

Trained using synthetic automotive operational data.

Both models use:

- 100 decision trees
- 80% training data
- 20% testing data
- Stratified train-test split
- Balanced class weights

## 8. Model Evaluation Results

| Metric | Machine Failure | Production Disruption |
|--------|-----------------|-----------------------|
| Accuracy | 98.40% | 100% |
| Precision | 78.12% | 100% |
| Recall | 73.53% | 100% |
| F1 Score | 75.76% | 100% |
| ROC-AUC | 96.23% | 100% |
| Average Precision | 79.21% | 100% |

The production disruption model achieved 100%
classification accuracy on synthetic test data
because its labels follow predefined operational rules.

These results do not establish real-world forecasting
performance.

## 9. System Architecture

Manufacturing Data
        |
Data Preprocessing
        |
Machine Learning Models
        |
Risk Assessment Engine
        |
Business Impact Analysis
        |
Recommendation Engine
        |
Streamlit Dashboard

## 10. Risk Classification

- LOW: Risk score below 40
- MEDIUM: Risk score from 40 to below 70
- HIGH: Risk score of 70 or above

The overall risk score combines model outputs
and operational risk indicators.

## 11. Business Impact Analysis

Production Shortfall = Target Output - Actual Output

Estimated Financial Impact =
Production Shortfall x Assumed Loss Per Unit

## 12. Dashboard Modules

1. Executive Dashboard
2. Machine Monitoring
3. Disruption Prediction
4. Material and Inventory
5. Quality Monitoring
6. Workforce and Production
7. Recommendations
8. Reports and Analytics

## 13. Project Structure

tcs/
    app.py
    data/
        raw/
            ai4i2020.csv
        processed/
            ai4i_cleaned.csv
            automotive_operations.csv
    models/
        train_models.py
        machine_failure_model.pkl
        disruption_model.pkl
        preprocessors.pkl
        metrics.json
    services/
        risk_engine.py
    requirements.txt
    README.md

## 14. Installation and Execution

Install dependencies:

    py -m pip install -r requirements.txt

Train the models if required:

    py models/train_models.py

Launch the application:

    py -m streamlit run app.py

Open:

http://localhost:8501

## 15. Expected Business Benefits

- Earlier identification of operational warning signs
- Improved maintenance planning
- Better inventory management
- Improved production continuity
- Reduced potential production losses
- Faster decision-making

These are intended benefits, not measured
real-world deployment outcomes.

## 16. Current Limitations

- Both datasets are synthetic.
- Actual factory sensor connectivity is not implemented.
- Future failure timing has not been validated.
- Financial impact uses assumed costs.
- Recommendations are rule-based.
- Alert status is stored within the application session.
- Full automated testing is pending.

## 17. Future Enhancements

- Real-time IoT sensor integration
- Industrial ERP integration
- Time-series forecasting
- SHAP-based explainable AI
- Persistent alert database
- Email and SMS notifications
- Cloud deployment
- Real-world industrial validation

## 18. Conclusion

AutoPart Intelligence demonstrates how machine learning
and operational analytics can support proactive
manufacturing decisions.

Predict | Prioritize | Prevent

Developed for the TCS Hackathon.
