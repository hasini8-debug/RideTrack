# RideTrack – Bike Sharing Demand Prediction

## Project Overview
RideTrack is a machine learning-based web application that predicts hourly bike rental demand using historical rental data, weather conditions, time and seasonal information.

Users can enter date, time and environmental details to estimate the expected number of bike rentals.

## Live Application
[Try RideTrack](https://ridetrack-ml.streamlit.app/)

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Random Forest Regression
- Streamlit
- Joblib
- ReportLab

## Machine Learning
The project compares three regression algorithms:
- Linear Regression
- Decision Tree Regression
- Random Forest Regression

Random Forest is optimized using:
- RandomizedSearchCV for hyperparameter tuning
- TimeSeriesSplit for time-aware cross-validation

The final model uses feature engineering and preprocessing to generate hourly bike rental demand predictions.

A rule-based adjustment ensures that predicted demand is zero on non-functioning days.

## Model Evaluation
The final tuned Random Forest model was evaluated on a chronological held-out test dataset.

| Metric | Score |
|---|---:|
| MAE | 202.66 |
| RMSE | 306.81 |
| R² Score | 0.7498 |

## Application Features
- Predict hourly bike rental demand.
- Customize date and hour.
- Enter weather and environmental conditions.
- Select season, holiday and functioning-day status.
- View estimated rental demand.
- Download prediction reports in PDF format.
- Explore model information and evaluation metrics.

## Project Structure

```text
RideTrack/
│
├── app/
│   └── streamlit_app.py
│
├── dataset/
│   ├── Bike Sharing Demand Prediction.csv
│   └── Cognitive Wellbeing Monitoring.csv
│
├── models/
│   └── bike_sharing_model.pkl
│
├── notebooks/
│   └── Bike_Sharing_Prediction.ipynb
│
├── project_structure.txt
├── requirements.txt
└── README.md
```

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/hasini8-debug/RideTrack.git
cd RideTrack
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
streamlit run app/streamlit_app.py
```

## Author

**Hasini J**  
Computer Science and Engineering Student