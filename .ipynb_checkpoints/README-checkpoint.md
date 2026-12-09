# Bike Sharing Demand Prediction

## Project Overview
A machine learning project that predicts hourly bike rental demand
based on weather conditions, time and seasonal information.

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Random Forest Regression
- Streamlit

## Machine Learning
The project compares Linear Regression, Decision Tree and
Random Forest models.

Random Forest is tuned using RandomizedSearchCV and
TimeSeriesSplit.

## Evaluation
The final tuned Random Forest model achieved:
- MAE: 209.91
- RMSE: 309.44
- R² Score: 0.7404

## Run the Application

Install dependencies:

pip install -r requirements.txt

Start the application:

streamlit run app/streamlit_app.py